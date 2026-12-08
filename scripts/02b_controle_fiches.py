"""Étape 6 : contrôle qualité des fiches extraites par scripts/02_extract.py.

N'appelle pas le LLM : lit seulement data/fiches.parquet, data/fiches.jsonl,
data/fiches_echecs.jsonl et le cache de l'étape 5.

Ce que fait le script :
1. compte les fiches valides et les échecs, la durée et les jetons consommés ;
2. trace la distribution des secteurs, des familles, des tons et des gravités ;
3. vérifie la cohérence avec la note de l'avis (gravité moyenne par note) ;
4. compare le secteur du LLM à celui de la regex quand l'avis a des parenthèses ;
5. vérifie que les 50 avis annotés ont la même fiche qu'au few-shot de l'étape 5 ;
6. tire 10 fiches au hasard (graine fixe) à relire à la main.

Lancement depuis la racine du dépôt :
    python scripts/02b_controle_fiches.py
"""
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on enregistre directement les figures en PNG
import matplotlib.pyplot as plt
import pandas as pd

from src.schema import FAMILLES, Ton

DATA = RACINE / "data"
RESULTATS = RACINE / "results"
CHAMPS_FICHE = ["secteur", "aspects", "aspects_bruts", "ton", "gravite"]


def lire_jsonl(chemin: Path) -> list[dict]:
    """Même lecture que dans 02_extract.py (non importable : son nom commence par un chiffre)."""
    if not chemin.exists():
        return []
    return [json.loads(ligne) for ligne in chemin.read_text(encoding="utf-8").splitlines() if ligne]


def bilan_extraction(fiches: pd.DataFrame) -> None:
    """Affiche le nombre de fiches et d'échecs, la durée et les jetons totaux."""
    journal = pd.DataFrame(lire_jsonl(DATA / "fiches.jsonl") + lire_jsonl(DATA / "fiches_echecs.jsonl"))
    # Deux extractions lancées en même temps écrivent deux fois le même avis :
    # on garde une ligne par avis pour que les totaux décrivent bien 1 000 avis.
    doublons = journal["id_source"].duplicated(keep="last")
    print(f"Lignes en double dans les jsonl (avis extraits deux fois) : {doublons.sum()}")
    journal = journal[~doublons]
    echecs = lire_jsonl(DATA / "fiches_echecs.jsonl")
    print(f"Fiches valides : {len(fiches)} ; échecs : {len(echecs)}")
    for echec in echecs:
        print(f"  échec {echec['id_source']} : {echec['erreur'][:120]}")
    # Les échecs réseau n'ont pas de jetons ni de durée : fillna(0) les compte pour rien.
    journal = journal.reindex(columns=["duree_s", "tentatives", "jetons_entree", "jetons_sortie"]).fillna(0)
    print(f"Temps d'appel cumulé : {journal['duree_s'].sum() / 60:.1f} min "
          f"(moyenne {journal['duree_s'].mean():.2f} s par avis, pauses non comprises)")
    print(f"Jetons : {journal['jetons_entree'].sum():,.0f} en entrée, {journal['jetons_sortie'].sum():,.0f} en sortie "
          f"(moyenne {journal['jetons_entree'].mean():,.0f} en entrée par avis)")
    print(f"Avis ayant demandé plus d'une tentative : {(journal['tentatives'] > 1).sum()}")


def tracer_distributions(fiches: pd.DataFrame) -> None:
    """Quatre diagrammes en barres : secteurs, familles, tons, gravités."""
    familles = fiches["aspects"].explode().value_counts().reindex(list(FAMILLES), fill_value=0)
    comptages = {
        "Secteurs": fiches["secteur"].value_counts().sort_values(),
        "Familles d'aspects (une fiche en a 1 à 4)": familles.sort_values(),
        "Tons": fiches["ton"].value_counts().reindex(list(Ton.__args__), fill_value=0),
        "Gravités": fiches["gravite"].value_counts().reindex(range(1, 6), fill_value=0),
    }
    figure, axes = plt.subplots(2, 2, figsize=(14, 11))
    for axe, (titre, serie) in zip(axes.flat, comptages.items()):
        # Barres horizontales pour les longues étiquettes, verticales pour tons et gravités.
        serie.plot.barh(ax=axe) if titre in ("Secteurs", "Familles d'aspects (une fiche en a 1 à 4)") else serie.plot.bar(ax=axe, rot=0)
        axe.set_title(titre)
        axe.set_xlabel("")
    figure.suptitle(f"Distribution des champs extraits ({len(fiches)} fiches)")
    figure.tight_layout()
    figure.savefig(RESULTATS / "etape6_distributions.png", dpi=120)
    plt.close(figure)
    for titre, serie in comptages.items():
        print(f"\n{titre} :\n{serie.sort_values(ascending=False).to_string()}")


def controler_notes(fiches: pd.DataFrame) -> None:
    """Gravité moyenne par note : une note basse devrait aller avec une gravité haute."""
    par_note = fiches.groupby("rating")["gravite"].agg(["count", "mean"]).round(2)
    print(f"\nGravité moyenne par note de l'avis :\n{par_note.to_string()}")
    print(f"Corrélation de Spearman note / gravité : {fiches['rating'].corr(fiches['gravite'], method='spearman'):.2f}")
    croise = pd.crosstab(fiches["rating"], fiches["gravite"]).reindex(columns=range(1, 6), fill_value=0)
    print(f"\nTableau croisé note (lignes) x gravité (colonnes) :\n{croise.to_string()}")

    figure, axe = plt.subplots(figsize=(7, 4.5))
    # Barres empilées : pour chaque note, la part de chaque gravité.
    (croise.div(croise.sum(axis=1), axis=0) * 100).plot.bar(
        stacked=True, ax=axe, rot=0,
        color=["#fee5d9", "#fcae91", "#fb6a4a", "#de2d26", "#67000d"])  # du plus clair (1) au plus foncé (5)
    axe.set_xlabel("Note de l'avis (étoiles)")
    axe.set_ylabel("% des fiches")
    axe.set_title("Gravité extraite selon la note de l'avis")
    axe.legend(title="Gravité", bbox_to_anchor=(1, 1))
    figure.tight_layout()
    figure.savefig(RESULTATS / "etape6_gravite_par_note.png", dpi=120)
    plt.close(figure)


def controler_secteur_regex(fiches: pd.DataFrame) -> None:
    """Quand l'avis écrit son secteur entre parenthèses, le LLM doit le recopier."""
    echantillon = pd.read_parquet(DATA / "sample.parquet")[["id_source", "secteur_regex"]]
    avec = fiches.merge(echantillon, on="id_source")
    avec = avec[avec["secteur_regex"].notna() & (avec["secteur_regex"] != "")]
    accord = (avec["secteur"] == avec["secteur_regex"]).mean()
    print(f"\nSecteur LLM = secteur regex sur les {len(avec)} avis avec parenthèses : {accord:.1%}")


def comparer_etape5(fiches: pd.DataFrame) -> None:
    """Les 50 avis annotés doivent avoir la même fiche qu'à l'étape 5 (même prompt, température 0)."""
    cache = [ligne for ligne in lire_jsonl(DATA / "etape5_reponses_llm.jsonl")
             if ligne["mode"] == "few_shot" and ligne["fiche"] is not None]
    reference = {ligne["id_source"]: ligne["fiche"] for ligne in cache}
    communs = fiches[fiches["id_source"].isin(reference)]
    ecarts = []
    for fiche in communs.itertuples():
        for champ in CHAMPS_FICHE:
            avant, maintenant = reference[fiche.id_source][champ], getattr(fiche, champ)
            maintenant = list(maintenant) if champ.startswith("aspects") else maintenant  # tableau -> liste
            if avant != maintenant:
                ecarts.append({"id_source": fiche.id_source, "champ": champ,
                               "etape5": str(avant), "etape6": str(maintenant)})
    ecarts = pd.DataFrame(ecarts, columns=["id_source", "champ", "etape5", "etape6"])
    ecarts.to_csv(RESULTATS / "etape6_ecarts_etape5.csv", sep=";", encoding="utf-8-sig", index=False)
    identiques = len(communs) - ecarts["id_source"].nunique()
    print(f"\nAvis annotés retrouvés : {len(communs)}/{len(reference)} ; fiches identiques à l'étape 5 : {identiques}")
    if len(ecarts):
        print(f"Écarts par champ :\n{ecarts['champ'].value_counts().to_string()}")


def tirer_relecture(fiches: pd.DataFrame) -> None:
    """10 fiches au hasard (graine 0) dans un CSV, pour la relecture à la main."""
    tirage = fiches.sample(10, random_state=0)
    tirage = tirage.assign(**{champ: tirage[champ].map(";".join) for champ in ("aspects", "aspects_bruts")})
    tirage.to_csv(RESULTATS / "etape6_relecture.csv", sep=";", encoding="utf-8-sig", index=False)
    print("\nÀ relire :")
    for fiche in tirage.itertuples():
        print(f"\n[{fiche.id_source}] note {fiche.rating} : {fiche.text}\n  -> {fiche.secteur} | {fiche.aspects} | "
              f"{fiche.aspects_bruts} | {fiche.ton} | gravité {fiche.gravite}")


def main() -> None:
    fiches = pd.read_parquet(DATA / "fiches.parquet")
    RESULTATS.mkdir(exist_ok=True)
    bilan_extraction(fiches)
    tracer_distributions(fiches)
    controler_notes(fiches)
    controler_secteur_regex(fiches)
    comparer_etape5(fiches)
    tirer_relecture(fiches)
    print("\nÉcrit : results/etape6_distributions.png, results/etape6_gravite_par_note.png, "
          "results/etape6_ecarts_etape5.csv, results/etape6_relecture.csv")


if __name__ == "__main__":
    main()
