"""Étape 4 : vérification des annotations, accord inter-annotateurs et fichier de référence.

Deux usages, lancés depuis la racine du dépôt :

    python scripts/03b_verifier_annotations.py
        1. valide chaque ligne remplie de annotateur_A.csv et annotateur_B.csv avec le
           modèle Fiche de src/schema.py, et affiche les erreurs ligne par ligne ;
        2. mesure l'accord entre A et B sur les avis annotés deux fois :
           pourcentage d'accord et kappa de Cohen (secteur, ton, gravité),
           indice de Jaccard moyen (familles d'aspects) ;
        3. écrit les désaccords dans data/annotation/desaccords.csv, avec une colonne
           vide « valeur_retenue » que le binôme remplit après discussion.

    python scripts/03b_verifier_annotations.py --finaliser
        part du fichier de A, applique les valeurs retenues de desaccords.csv,
        revalide les 50 fiches et écrit data/annotations.csv (le fichier de référence).

Les fichiers de A et B ne sont jamais modifiés par le script : la mesure d'accord
reste donc reproductible, même après la résolution des désaccords.

Options --dossier et --sortie : uniquement pour tester le script sur une copie
remplie de valeurs factices, sans toucher aux vrais fichiers de data/.
Aucun appel au LLM.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from pydantic import ValidationError
from sklearn.metrics import cohen_kappa_score

# Rend « from src.schema import Fiche » possible quand on lance le script directement.
RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from src.schema import Fiche  # noqa: E402

CHAMPS_FICHE = ["secteur", "aspects", "aspects_bruts", "ton", "gravite"]
# Champs qui sont des listes : dans le CSV, leurs éléments sont séparés par « ; ».
CHAMPS_LISTE = ["aspects", "aspects_bruts"]


def lire_csv_excel(chemin: Path) -> pd.DataFrame:
    """Lit un CSV écrit pour Excel (séparateur « ; », UTF-8 avec BOM).

    dtype=str et keep_default_na=False : chaque cellule reste un texte, et une cellule
    vide donne "" au lieu de NaN. Sinon pandas lirait la gravité comme un nombre décimal
    (4.0) et les cellules vides comme NaN, ce qui compliquerait la validation.
    """
    return pd.read_csv(chemin, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)


def decouper(cellule: str) -> list[str]:
    """« prix ; délais » -> ["prix", "délais"]. Les espaces et les éléments vides sont ignorés."""
    return [element.strip() for element in cellule.split(";") if element.strip()]


def ligne_en_fiche(ligne: pd.Series) -> Fiche:
    """Transforme une ligne du CSV en Fiche validée ; lève ValueError si elle est invalide."""
    donnees = {champ: ligne[champ].strip() for champ in CHAMPS_FICHE}
    for champ in CHAMPS_LISTE:
        donnees[champ] = decouper(ligne[champ])
    donnees["aspects_bruts"] = [aspect.lower() for aspect in donnees["aspects_bruts"]]
    # La gravité reste un texte ("4") : Pydantic le convertit en entier, ou refuse "4,5" ou "".
    fiche = Fiche(**donnees)  # lève ValidationError (sous-classe de ValueError) si invalide
    # Le schéma ne l'interdit pas (il le demande seulement au LLM), mais le guide si :
    # une famille en double fausserait l'indice de Jaccard.
    if len(set(fiche.aspects)) != len(fiche.aspects):
        raise ValueError(f"aspects : famille en double dans {fiche.aspects}")
    return fiche


def message_erreur(erreur: ValueError) -> str:
    """Résume une erreur de validation en une ligne par champ fautif."""
    if isinstance(erreur, ValidationError):
        return " | ".join(f"{'.'.join(map(str, e['loc']))} : {e['msg']} (reçu : {e['input']!r})" for e in erreur.errors())
    return str(erreur)


def valider(df: pd.DataFrame, nom: str) -> dict[int, Fiche]:
    """Valide les lignes remplies d'un fichier d'annotation.

    Renvoie les fiches valides, indexées par id_source. Les erreurs sont affichées
    avec le numéro de ligne tel qu'Excel le montre (ligne 1 = en-têtes, donc index + 2).
    """
    fiches, vides, erreurs = {}, 0, 0
    for index, ligne in df.iterrows():
        if not any(ligne[champ].strip() for champ in CHAMPS_FICHE):
            vides += 1  # ligne pas encore annotée : ce n'est pas une erreur
            continue
        try:
            fiches[int(ligne["id_source"])] = ligne_en_fiche(ligne)
        except ValueError as erreur:
            erreurs += 1
            print(f"  [{nom}] ligne {index + 2} (id_source {ligne['id_source']}) : {message_erreur(erreur)}")
    print(f"{nom} : {len(fiches)} fiches valides, {erreurs} en erreur, {vides} non remplies (sur {len(df)}).")
    return fiches


def en_cellule(fiche: Fiche, champ: str) -> str:
    """Valeur d'un champ de la fiche, écrite comme dans une cellule du CSV."""
    valeur = getattr(fiche, champ)
    return ";".join(valeur) if isinstance(valeur, list) else str(valeur)


def jaccard(a: set, b: set) -> float:
    """Indice de Jaccard : éléments communs / éléments distincts (1 = ensembles identiques)."""
    return len(a & b) / len(a | b)


def mesurer_accord(fiches_a: dict[int, Fiche], fiches_b: dict[int, Fiche], textes: dict[int, str]) -> pd.DataFrame:
    """Affiche l'accord entre A et B et renvoie la liste des désaccords (une ligne par champ)."""
    ids = sorted(fiches_a.keys() & fiches_b.keys())
    print(f"\nAccord inter-annotateurs sur {len(ids)} avis annotés par A et B :")
    if not ids:
        return pd.DataFrame()

    for champ in ["secteur", "ton", "gravite"]:
        valeurs_a = [getattr(fiches_a[i], champ) for i in ids]
        valeurs_b = [getattr(fiches_b[i], champ) for i in ids]
        pourcentage = 100 * sum(a == b for a, b in zip(valeurs_a, valeurs_b)) / len(ids)
        # Le kappa vaut NaN (avec un avertissement) si A et B ont mis la même valeur partout :
        # l'accord attendu par hasard vaut alors 1 et la formule divise par zéro.
        kappa = cohen_kappa_score(valeurs_a, valeurs_b)
        ligne = f"  {champ:<8} accord {pourcentage:5.1f} %   kappa {kappa:.2f}"
        if champ == "gravite":
            # Pondéré linéairement : 4 contre 5 est un demi-désaccord comparé à 3 contre 5.
            ligne += f"   kappa pondéré {cohen_kappa_score(valeurs_a, valeurs_b, weights='linear'):.2f}"
        print(ligne)

    jaccards = [jaccard(set(fiches_a[i].aspects), set(fiches_b[i].aspects)) for i in ids]
    identiques = sum(j == 1 for j in jaccards)
    print(f"  aspects  Jaccard moyen {sum(jaccards) / len(ids):.2f}   ({identiques}/{len(ids)} avis avec les mêmes familles)")

    desaccords = []
    for i in ids:
        for champ in CHAMPS_FICHE:
            a, b = getattr(fiches_a[i], champ), getattr(fiches_b[i], champ)
            # Pour les listes, l'ordre ne compte pas : on compare des ensembles.
            if champ in CHAMPS_LISTE:
                a, b = set(a), set(b)
            if a != b:
                desaccords.append({
                    "id_source": i,
                    "text": textes[i],
                    "champ": champ,
                    "valeur_A": en_cellule(fiches_a[i], champ),
                    "valeur_B": en_cellule(fiches_b[i], champ),
                    "valeur_retenue": "",
                })
    return pd.DataFrame(desaccords, columns=["id_source", "text", "champ", "valeur_A", "valeur_B", "valeur_retenue"])


def verifier(dossier: Path) -> None:
    """Usage par défaut : validation, accord et liste des désaccords."""
    df_a = lire_csv_excel(dossier / "annotateur_A.csv")
    df_b = lire_csv_excel(dossier / "annotateur_B.csv")
    fiches_a = valider(df_a, "A")
    fiches_b = valider(df_b, "B")

    ids_doubles = set(df_b["id_source"].astype(int))
    manquants = ids_doubles - (fiches_a.keys() & fiches_b.keys())
    if manquants:
        print(f"\nAttention : {len(manquants)} avis en double ne sont pas remplis et valides chez A et B :{sorted(manquants)}.")
        print("Ils sont exclus de la mesure d'accord. Corrigez-les puis relancez.")

    textes = dict(zip(df_a["id_source"].astype(int), df_a["text"]))
    desaccords = mesurer_accord(fiches_a, fiches_b, textes)

    if desaccords.empty:
        return
    print(f"\n{len(desaccords)} désaccords à discuter :")
    for d in desaccords.itertuples():
        print(f"  id {d.id_source:<5} {d.champ:<14} A = {d.valeur_A:<45} B = {d.valeur_B}")

    chemin = dossier / "desaccords.csv"
    if chemin.exists():
        # Ne pas écraser : le binôme y a peut-être déjà écrit ses décisions.
        print(f"\n{chemin.name} existe déjà : il n'est pas réécrit. Supprimez-le pour le régénérer.")
    elif manquants:
        print(f"\n{chemin.name} n'est pas écrit tant que des avis en double sont invalides.")
    else:
        desaccords.to_csv(chemin, sep=";", encoding="utf-8-sig", index=False)
        print(f"\nDésaccords écrits dans {chemin} : remplissez la colonne valeur_retenue après discussion,")
        print("puis lancez : python scripts/03b_verifier_annotations.py --finaliser")


def finaliser(dossier: Path, sortie: Path) -> None:
    """Applique les valeurs retenues au fichier de A et écrit le fichier de référence."""
    df_a = lire_csv_excel(dossier / "annotateur_A.csv")
    if not (dossier / "desaccords.csv").exists():
        raise SystemExit("desaccords.csv absent : lancez d'abord le script sans --finaliser.")
    desaccords = lire_csv_excel(dossier / "desaccords.csv")

    non_tranches = desaccords[desaccords["valeur_retenue"].str.strip() == ""]
    if not non_tranches.empty:
        raise SystemExit(f"{len(non_tranches)} désaccords sans valeur_retenue (ids {sorted(set(non_tranches['id_source']))}).")

    # Le fichier de A sert de base ; on remplace seulement les cellules en désaccord.
    reference = df_a.set_index("id_source")
    # Sans ce contrôle, .loc ajouterait une ligne pour un id inconnu (faute de frappe dans le CSV).
    assert desaccords["id_source"].isin(reference.index).all(), "id_source de desaccords.csv absent du fichier de A"
    for d in desaccords.itertuples():
        reference.loc[d.id_source, d.champ] = d.valeur_retenue
    reference = reference.reset_index()

    fiches = valider(reference, "référence")
    if len(fiches) != len(reference):
        raise SystemExit("Le fichier de référence n'est pas complet et valide : rien n'est écrit.")

    # On réécrit les valeurs normalisées par Fiche (espaces retirés, aspects bruts en minuscules).
    lignes = [{"id_source": i, "text": texte, **{c: en_cellule(fiches[int(i)], c) for c in CHAMPS_FICHE}}
              for i, texte in zip(reference["id_source"], reference["text"])]
    pd.DataFrame(lignes).to_csv(sortie, sep=";", encoding="utf-8-sig", index=False)
    print(f"{len(lignes)} fiches de référence écrites dans {sortie}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--finaliser", action="store_true", help="écrit le fichier de référence")
    parser.add_argument("--dossier", type=Path, default=RACINE / "data" / "annotation")
    parser.add_argument("--sortie", type=Path, default=RACINE / "data" / "annotations.csv")
    args = parser.parse_args()
    if args.finaliser:
        finaliser(args.dossier, args.sortie)
    else:
        verifier(args.dossier)


if __name__ == "__main__":
    main()
