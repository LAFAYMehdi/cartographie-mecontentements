"""Étape 5 : expérience générative, évaluation de l'extraction sur les 50 avis annotés.

On compare trois façons de remplir une fiche, sur les 50 avis de data/annotations.csv
(la référence construite à la main à l'étape 4) :
- le LLM en zero-shot (consignes + schéma, sans exemple) ;
- le LLM en few-shot (mêmes consignes + 5 avis annotés) ;
- une regex, pour le secteur seulement : c'est la base de comparaison
  (« le LLM fait-il mieux qu'une règle simple ? »).

Ce que fait le script, dans l'ordre :
1. lit la référence ;
2. appelle le LLM pour chaque avis et chaque mode, SAUF si la réponse est déjà dans
   le cache (data/etape5_reponses_llm.jsonl) : relancer le script ne refait pas
   les appels déjà payés ;
3. calcule les métriques de chaque mode et les écrit dans results/etape5_comparaison.csv ;
4. liste chaque erreur dans results/etape5_erreurs.csv ;
5. trace deux figures : scores comparés et matrices de confusion (ton, gravité).

Lancement depuis la racine du dépôt, avec un fichier .env rempli :
    python scripts/04_eval_extraction.py
Coût du premier lancement : 100 appels au LLM (50 avis x 2 modes), environ 5 minutes.
Les lancements suivants n'appellent plus le LLM (tout est dans le cache).
"""
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on enregistre directement les figures en PNG
import matplotlib.pyplot as plt
import pandas as pd
from openai import RateLimitError
from sklearn.metrics import ConfusionMatrixDisplay

from src.config import LLM_MODEL
from src.llm import extraire_fiche
from src.schema import Ton

REFERENCE = RACINE / "data" / "annotations.csv"
# Le cache est dans data/ et il est commité : le correcteur peut relancer le script
# et retrouver exactement nos chiffres, sans clé d'API.
CACHE = RACINE / "data" / "etape5_reponses_llm.jsonl"
RESULTATS = RACINE / "results"

MODES_LLM = ("zero_shot", "few_shot")
# Pause entre deux appels : l'offre gratuite de Mistral limite le nombre de requêtes
# par seconde. Mieux vaut attendre un peu à chaque appel que de se faire refuser.
PAUSE_ENTRE_APPELS_S = 1.5
# Le SDK openai réessaie déjà seul sur une erreur 429 (max_retries=5 dans src/llm.py),
# mais avec des attentes courtes. Si le quota reste dépassé, on attend plus longtemps ici.
ATTENTE_APRES_429_S = 30
NB_ESSAIS_APRES_429 = 3

# Même regex que scripts/01_prepare_data.py (copiée : un nom de fichier qui commence
# par un chiffre ne peut pas être importé). Elle lit le secteur dans « pour ce service (hôtel) ».
SECTEUR_RE = r"pour ce service \(([^)]+)\)"

# Accord entre les deux annotateurs humains sur les familles (étape 4, 15 avis).
JACCARD_HUMAIN = 0.41

TONS = list(Ton.__args__)
GRAVITES = [1, 2, 3, 4, 5]


# ---------------------------------------------------------------------------
# Petites fonctions de comparaison
# ---------------------------------------------------------------------------

def normaliser(texte: str) -> str:
    """Met un aspect brut en minuscules et sans accents : « Fraîcheur » -> « fraicheur ».

    L'étape 4 a montré que beaucoup d'écarts entre annotateurs n'étaient que des
    accents oubliés. On ne veut pas compter ces écarts comme des erreurs du LLM.
    NFD sépare chaque lettre de son accent (« î » -> « i » + « ^ ») ; on jette ensuite
    les accents (catégorie Unicode « Mn »).
    """
    decompose = unicodedata.normalize("NFD", texte.lower().strip())
    return "".join(c for c in decompose if unicodedata.category(c) != "Mn")


def jaccard(a: set, b: set) -> float:
    """Indice de Jaccard : éléments communs / éléments distincts des deux ensembles.

    {prix, délai} et {prix, service_client} -> 1 commun / 3 distincts = 0,33.
    """
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


# Auto-contrôle : si ces deux fonctions se trompent, toutes les métriques sont fausses.
assert normaliser(" Fraîcheur ") == "fraicheur"
assert abs(jaccard({"prix", "delai"}, {"prix", "service_client"}) - 1 / 3) < 1e-9


def aspects_listes_dans_avis(texte: str) -> set[str]:
    """Mots du 2e segment de l'avis, celui qui liste les aspects (même découpage qu'à l'étape 2).

    « Décevant pour ce service (hôtel). chambre décevant ; literie décevant. Plus jamais. »
    -> le segment « chambre décevant ; literie décevant ». Sert à repérer un aspect brut
    prédit qui n'en vient pas, donc tiré d'une phrase générale (« suivi », « rigueur »…).
    """
    segments = texte.split(". ", 2)
    return set(normaliser(segments[1]).replace(";", " ").split()) if len(segments) > 1 else set()


# ---------------------------------------------------------------------------
# Données : référence, appels au LLM avec cache, regex
# ---------------------------------------------------------------------------

def charger_reference() -> pd.DataFrame:
    """Lit data/annotations.csv (code donné à la fin de docs/etapes/etape4.md)."""
    reference = pd.read_csv(REFERENCE, sep=";", encoding="utf-8-sig")
    reference["aspects"] = reference["aspects"].str.split(";")
    reference["aspects_bruts"] = reference["aspects_bruts"].str.split(";")
    # Secteur trouvé par la regex ("" si l'avis n'a pas de parenthèses).
    reference["secteur_regex"] = reference["text"].str.extract(SECTEUR_RE)[0].fillna("")
    reference["avec_parentheses"] = reference["secteur_regex"] != ""
    return reference


def charger_cache() -> dict:
    """Renvoie les réponses déjà obtenues, indexées par (mode, id_source)."""
    if not CACHE.exists():
        return {}
    lignes = [json.loads(ligne) for ligne in CACHE.read_text(encoding="utf-8").splitlines() if ligne]
    return {(ligne["mode"], ligne["id_source"]): ligne for ligne in lignes}


def appeler_llm(texte: str, mode: str) -> dict:
    """Extrait une fiche et renvoie tout ce qu'on veut mesurer : fiche, durée, tentatives, jetons.

    Une erreur 429 (quota dépassé) n'est pas une erreur du modèle : on attend et on
    recommence. Un échec de validation après 3 tentatives (RuntimeError de src/llm.py),
    lui, est une vraie erreur du modèle : on l'enregistre avec fiche = None.
    """
    for essai in range(1, NB_ESSAIS_APRES_429 + 1):
        journal = {}
        debut = time.perf_counter()
        try:
            fiche = extraire_fiche(texte, mode=mode, journal=journal).model_dump()
            erreur = None
        except RateLimitError:
            print(f"  Quota dépassé (429), attente de {ATTENTE_APRES_429_S} s (essai {essai}/{NB_ESSAIS_APRES_429})")
            time.sleep(ATTENTE_APRES_429_S)
            continue
        except RuntimeError as exception:
            fiche, erreur = None, str(exception)
        # Durée de l'appel complet, nouvelles tentatives comprises : c'est ce que
        # coûtera vraiment chaque avis lors de l'extraction en lot de l'étape 6.
        duree = time.perf_counter() - debut
        return {"fiche": fiche, "erreur": erreur, "duree_s": round(duree, 3), **journal}
    raise RuntimeError("Quota toujours dépassé : relancer le script plus tard (le cache garde ce qui est fait).")


def extraire_avec_cache(reference: pd.DataFrame) -> dict:
    """Obtient les fiches des 50 avis dans les deux modes, en n'appelant le LLM que si besoin.

    Chaque réponse est écrite dans le cache dès qu'elle arrive (une ligne JSON par
    réponse) : si le script s'arrête au 30e avis, les 29 premiers ne seront pas refaits.
    Renvoie {mode: DataFrame des prédictions, une ligne par avis, même ordre que la référence}.
    """
    cache = charger_cache()
    with CACHE.open("a", encoding="utf-8") as fichier:
        for mode in MODES_LLM:
            for numero, avis in enumerate(reference.itertuples(), start=1):
                if (mode, avis.id_source) in cache:
                    continue
                print(f"[{mode}] avis {numero}/{len(reference)} (id {avis.id_source})")
                resultat = appeler_llm(avis.text, mode)
                ligne = {"mode": mode, "id_source": avis.id_source, "modele": LLM_MODEL, **resultat}
                fichier.write(json.dumps(ligne, ensure_ascii=False) + "\n")
                fichier.flush()  # écrit tout de suite sur le disque, pas seulement à la fin
                cache[(mode, avis.id_source)] = ligne
                time.sleep(PAUSE_ENTRE_APPELS_S)

    predictions = {}
    for mode in MODES_LLM:
        lignes = []
        for id_source in reference["id_source"]:
            reponse = cache[(mode, id_source)]
            # Fiche manquante (échec après 3 tentatives) : valeurs vides, comptées
            # comme fausses partout (gravité NaN : ni exacte ni à ±1).
            fiche = reponse["fiche"] or {
                "secteur": "", "aspects": [], "aspects_bruts": [], "ton": "", "gravite": float("nan"),
            }
            lignes.append({**fiche, **{cle: reponse[cle] for cle in ("tentatives", "jetons_entree", "jetons_sortie", "duree_s")},
                           "valide": reponse["fiche"] is not None})
        predictions[mode] = pd.DataFrame(lignes)
    return predictions


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------

def metriques_secteur(reference: pd.DataFrame, secteurs_predits: pd.Series) -> dict:
    """Exactitude du secteur : sur les 50 avis, puis avec et sans parenthèses séparément."""
    juste = secteurs_predits.values == reference["secteur"].values
    avec = reference["avec_parentheses"].values
    return {
        "secteur_exactitude": juste.mean(),
        "secteur_exactitude_avec_parentheses": juste[avec].mean(),
        "secteur_exactitude_sans_parentheses": juste[~avec].mean(),
    }


def metriques_fiche(reference: pd.DataFrame, pred: pd.DataFrame) -> dict:
    """Toutes les métriques d'un mode LLM (secteur, ton, gravité, familles, aspects bruts, coût)."""
    ecart_gravite = pred["gravite"] - reference["gravite"]  # > 0 : le LLM surestime

    # Familles : pour chaque avis, on compare l'ensemble prédit P à l'ensemble de référence R.
    # précision = part des familles prédites qui sont justes = |P ∩ R| / |P|
    # rappel    = part des familles attendues qui sont trouvées = |P ∩ R| / |R|
    familles = [(set(p), set(r)) for p, r in zip(pred["aspects"], reference["aspects"])]
    precision = [len(p & r) / len(p) if p else 0.0 for p, r in familles]
    rappel = [len(p & r) / len(r) for p, r in familles]
    bruts = [
        jaccard({normaliser(a) for a in p}, {normaliser(a) for a in r})
        for p, r in zip(pred["aspects_bruts"], reference["aspects_bruts"])
    ]
    return {
        **metriques_secteur(reference, pred["secteur"]),
        "ton_exactitude": (pred["ton"] == reference["ton"]).mean(),
        "gravite_exactitude": (ecart_gravite == 0).mean(),
        "gravite_exactitude_a_1_pres": (ecart_gravite.abs() <= 1).mean(),
        "gravite_ecart_absolu_moyen": ecart_gravite.abs().mean(),
        "gravite_biais_moyen": ecart_gravite.mean(),
        "familles_jaccard": sum(jaccard(p, r) for p, r in familles) / len(familles),
        "familles_precision": sum(precision) / len(precision),
        "familles_rappel": sum(rappel) / len(rappel),
        "familles_identiques": sum(p == r for p, r in familles) / len(familles),
        "aspects_bruts_jaccard": sum(bruts) / len(bruts),
        "qualite_produit_nb_avis_predit": sum("qualite_produit" in p for p in pred["aspects"]),
        "qualite_produit_nb_avis_reference": sum("qualite_produit" in r for r in reference["aspects"]),
        "json_valide_du_premier_coup": (pred["tentatives"] == 1).mean(),
        "nouvelles_tentatives_total": int((pred["tentatives"] - 1).sum()),
        "echecs_apres_3_tentatives": int((~pred["valide"]).sum()),
        "temps_moyen_par_avis_s": pred["duree_s"].mean(),
        "jetons_entree_moyens_par_avis": pred["jetons_entree"].mean(),
        "jetons_sortie_moyens_par_avis": pred["jetons_sortie"].mean(),
    }


def compter_desaccords(reference: pd.DataFrame, predictions: dict) -> None:
    """Affiche, champ par champ, sur combien d'avis zero-shot et few-shot diffèrent vraiment.

    Une différence d'exactitude de 4 points ne représente que 2 avis sur 50. Ce qui compte,
    ce sont les avis où un seul des deux modes a raison : s'ils sont rares et répartis
    dans les deux sens, la différence n'est pas significative.
    """
    zero, few = predictions["zero_shot"], predictions["few_shot"]
    print("\nAvis où un seul des deux modes a raison (zero-shot seul / few-shot seul) :")
    for champ in ("secteur", "ton", "gravite"):
        juste_zero = zero[champ].values == reference[champ].values
        juste_few = few[champ].values == reference[champ].values
        print(f"  {champ:8s} : {(juste_zero & ~juste_few).sum()} / {(juste_few & ~juste_zero).sum()}")


# ---------------------------------------------------------------------------
# Analyse des erreurs
# ---------------------------------------------------------------------------

def lister_erreurs(reference: pd.DataFrame, predictions: dict) -> pd.DataFrame:
    """Une ligne par erreur : mode, avis, champ, référence, prédiction et une remarque.

    La remarque nomme l'erreur typique quand on sait la reconnaître automatiquement :
    gravité surestimée, `qualite_produit` en trop, aspect brut tiré d'une phrase générale.
    """
    erreurs = []

    def ajouter(mode, avis, champ, ref, pred, remarque=""):
        erreurs.append({"mode": mode, "id_source": avis.id_source, "champ": champ, "reference": ref,
                        "prediction": pred, "remarque": remarque, "texte": avis.text})

    for avis, regex in zip(reference.itertuples(), reference["secteur_regex"]):
        if regex != avis.secteur:
            ajouter("regex", avis, "secteur", avis.secteur, regex, "pas de parenthèses : la regex ne répond rien")

    for mode, pred in predictions.items():
        for avis, p in zip(reference.itertuples(), pred.itertuples()):
            if p.secteur != avis.secteur:
                ajouter(mode, avis, "secteur", avis.secteur, p.secteur,
                        "secteur écrit entre parenthèses" if avis.avec_parentheses else "secteur à déduire")
            if p.ton != avis.ton:
                ajouter(mode, avis, "ton", avis.ton, p.ton)
            if p.gravite != avis.gravite:
                ecart = p.gravite - avis.gravite
                ajouter(mode, avis, "gravite", avis.gravite, p.gravite,
                        f"surestimée de {ecart:g}" if ecart > 0 else f"sous-estimée de {-ecart:g}")
            if set(p.aspects) != set(avis.aspects):
                en_trop, manquantes = set(p.aspects) - set(avis.aspects), set(avis.aspects) - set(p.aspects)
                remarque = f"en trop : {sorted(en_trop)} ; manquantes : {sorted(manquantes)}"
                if "qualite_produit" in en_trop:
                    remarque = "qualite_produit en trop. " + remarque
                ajouter(mode, avis, "familles", ";".join(avis.aspects), ";".join(p.aspects), remarque)
            bruts_ref = {normaliser(a) for a in avis.aspects_bruts}
            bruts_pred = {normaliser(a) for a in p.aspects_bruts}
            if bruts_pred != bruts_ref:
                remarque = f"en trop : {sorted(bruts_pred - bruts_ref)} ; manquants : {sorted(bruts_ref - bruts_pred)}"
                # Un aspect en trop dont aucun mot n'est dans la liste d'aspects de l'avis
                # vient forcément d'une phrase générale (« Manque de rigueur et de suivi »…).
                liste = aspects_listes_dans_avis(avis.text)
                if any(not set(a.split()) & liste for a in bruts_pred - bruts_ref):
                    remarque = "phrase générale prise pour un aspect. " + remarque
                ajouter(mode, avis, "aspects_bruts", ";".join(avis.aspects_bruts), ";".join(p.aspects_bruts), remarque)
    return pd.DataFrame(erreurs)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def tracer_comparaison(tableau: pd.DataFrame) -> None:
    """Diagramme en barres : les scores entre 0 et 1 des trois méthodes, côte à côte."""
    scores = {
        "secteur_exactitude": "Secteur\n(50 avis)",
        "secteur_exactitude_avec_parentheses": "Secteur\navec ( )",
        "secteur_exactitude_sans_parentheses": "Secteur\nsans ( )",
        "ton_exactitude": "Ton",
        "gravite_exactitude": "Gravité\nexacte",
        "gravite_exactitude_a_1_pres": "Gravité\nà ±1",
        "familles_jaccard": "Familles\n(Jaccard)",
        "aspects_bruts_jaccard": "Aspects bruts\n(Jaccard)",
    }
    donnees = tableau.loc[list(scores)].rename(index=scores)
    ax = donnees.plot.bar(figsize=(11, 5), rot=0, color=["#4C72B0", "#DD8452", "#8C8C8C"], width=0.8)
    # Repère de l'accord humain sur les familles, au-dessus du groupe « Familles ».
    position = list(scores).index("familles_jaccard")
    ax.hlines(JACCARD_HUMAIN, position - 0.4, position + 0.4, colors="black", linestyles="--")
    ax.text(position, JACCARD_HUMAIN + 0.02, "accord humain", ha="center", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (1 = parfait)")
    ax.set_title(f"Étape 5 : extraction sur 50 avis annotés ({LLM_MODEL})")
    ax.legend(title="Méthode")
    plt.tight_layout()
    plt.savefig(RESULTATS / "etape5_comparaison.png", dpi=120)
    plt.close()


def tracer_confusions(reference: pd.DataFrame, predictions: dict) -> None:
    """Matrices de confusion du ton et de la gravité, pour chaque mode LLM.

    Ligne = valeur de référence, colonne = valeur prédite : la diagonale compte les
    bonnes réponses, une case hors diagonale montre quelle valeur est prise pour quelle autre.
    """
    figure, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ligne, (mode, pred) in enumerate(predictions.items()):
        ConfusionMatrixDisplay.from_predictions(
            reference["ton"], pred["ton"], labels=TONS, ax=axes[ligne, 0], colorbar=False, cmap="Blues")
        axes[ligne, 0].set_title(f"Ton — {mode}")
        ConfusionMatrixDisplay.from_predictions(
            reference["gravite"], pred["gravite"].fillna(0).astype(int), labels=GRAVITES,
            ax=axes[ligne, 1], colorbar=False, cmap="Blues")
        axes[ligne, 1].set_title(f"Gravité — {mode}")
    for ax in axes.flat:
        ax.set_xlabel("Prédiction du LLM")
        ax.set_ylabel("Référence (annotation)")
    plt.tight_layout()
    plt.savefig(RESULTATS / "etape5_confusions.png", dpi=120)
    plt.close()


# ---------------------------------------------------------------------------

def main() -> None:
    reference = charger_reference()
    assert len(reference) == 50 and reference["id_source"].is_unique
    predictions = extraire_avec_cache(reference)

    # Tableau : une ligne par métrique, une colonne par méthode. La regex n'a que le secteur.
    tableau = pd.DataFrame({
        **{mode: metriques_fiche(reference, pred) for mode, pred in predictions.items()},
        "regex": metriques_secteur(reference, reference["secteur_regex"]),
    })
    RESULTATS.mkdir(exist_ok=True)
    tableau.round(3).to_csv(RESULTATS / "etape5_comparaison.csv", sep=";", encoding="utf-8-sig",
                            index_label="metrique")
    erreurs = lister_erreurs(reference, predictions)
    erreurs.to_csv(RESULTATS / "etape5_erreurs.csv", sep=";", encoding="utf-8-sig", index=False)
    tracer_comparaison(tableau)
    tracer_confusions(reference, predictions)

    print(f"\nRéférence : {len(reference)} avis, dont {(~reference['avec_parentheses']).sum()} sans parenthèses")
    print(tableau.round(3).astype(object).fillna("—").to_string())
    compter_desaccords(reference, predictions)
    print("\nNombre d'erreurs par mode et par champ :")
    print(erreurs.groupby(["mode", "champ"]).size().unstack(fill_value=0).to_string())
    for motif in ("qualite_produit en trop", "phrase générale", "surestimée", "sous-estimée"):
        nombre = erreurs[erreurs["remarque"].str.contains(motif)].groupby("mode").size().to_dict()
        print(f"  « {motif} » : {nombre}")
    print("\nÉcrit : results/etape5_comparaison.csv, results/etape5_erreurs.csv, "
          "results/etape5_comparaison.png, results/etape5_confusions.png")


if __name__ == "__main__":
    main()
