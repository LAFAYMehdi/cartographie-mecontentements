"""Étape 4 : tirage des 50 avis à annoter à la main et création des fichiers d'annotation.

Ces 50 avis annotés par le binôme sont la « vérité terrain » de l'étape 5 :
on y comparera les fiches produites par le LLM aux fiches écrites par des humains.

Ce que fait le script, dans l'ordre :
1. lit l'échantillon de l'étape 2 (data/sample.parquet, 1 000 avis négatifs) ;
2. retire les 5 avis du few-shot (data/few_shot.json) : le LLM les voit dans son
   prompt, les évaluer dessus reviendrait à lui donner les réponses ;
3. tire 10 avis SANS secteur entre parenthèses (2 par note) et 40 avis AVEC
   secteur (8 par note), pour que toutes les notes de 1 à 5 soient représentées ;
4. désigne 15 de ces 50 avis (3 par note) pour la double annotation ;
5. écrit les fichiers à remplir, dans un ordre mélangé.

Sorties (dans data/annotation/) :
- selection.csv     : les 50 avis tirés, avec leur note et leur secteur regex (référence) ;
- annotateur_A.csv  : les 50 avis, champs d'annotation vides, à remplir par le membre A ;
- annotateur_B.csv  : les 15 avis en double, champs vides, à remplir par le membre B.

Aucun appel au LLM. Lancement depuis la racine du dépôt :
    python scripts/03a_selection_annotation.py
Le tirage est identique à chaque exécution (random_state fixé). Le script refuse
d'écraser des fichiers d'annotation existants, pour ne pas effacer un travail en cours.
"""
import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
DOSSIER = DATA / "annotation"

# Même graine qu'à l'étape 2 : le binôme et le correcteur obtiennent les mêmes 50 avis.
RANDOM_STATE = 42
# 2 avis sans secteur par note (soit 10) : environ 20 % des avis de l'échantillon
# n'ont pas de secteur écrit, on garde à peu près cette proportion.
SANS_SECTEUR_PAR_NOTE = 2
AVEC_SECTEUR_PAR_NOTE = 8
# 3 avis par note en double (soit 15) : assez pour un premier kappa, sans doubler tout le travail.
DOUBLE_PAR_NOTE = 3

# Champs que les annotateurs remplissent. Les noms reprennent ceux du modèle Fiche
# (src/schema.py) pour pouvoir valider chaque ligne directement avec ce modèle.
CHAMPS_A_REMPLIR = ["secteur", "aspects", "aspects_bruts", "ton", "gravite", "commentaire"]


def ecrire_csv_excel(df: pd.DataFrame, chemin: Path) -> None:
    """Écrit un CSV qui s'ouvre correctement dans Excel sous Windows.

    - sep=";" : Excel en français attend le point-virgule (la virgule y sert aux décimales) ;
    - encoding="utf-8-sig" : UTF-8 précédé d'un BOM, la marque qui dit à Excel
      « ce fichier est en UTF-8 ». Sans elle, Excel affiche « DÃ©cevant » au lieu de « Décevant ».
    """
    df.to_csv(chemin, sep=";", encoding="utf-8-sig", index=False)


def main() -> None:
    sample = pd.read_parquet(DATA / "sample.parquet")

    with open(DATA / "few_shot.json", encoding="utf-8") as f:
        ids_few_shot = {exemple["id_source"] for exemple in json.load(f)}
    candidats = sample[~sample["id_source"].isin(ids_few_shot)]

    # Tirage stratifié par note, séparément pour les avis avec et sans secteur écrit.
    # groupby("rating").sample(n) tire n avis dans CHAQUE note : c'est la stratification.
    sans_secteur = candidats[candidats["secteur_regex"] == ""]
    avec_secteur = candidats[candidats["secteur_regex"] != ""]
    selection = pd.concat([
        sans_secteur.groupby("rating").sample(n=SANS_SECTEUR_PAR_NOTE, random_state=RANDOM_STATE),
        avec_secteur.groupby("rating").sample(n=AVEC_SECTEUR_PAR_NOTE, random_state=RANDOM_STATE),
    ])

    # Avis en double : 3 par note, pris dans les 50 (avec ou sans secteur, au hasard).
    ids_double = set(selection.groupby("rating").sample(n=DOUBLE_PAR_NOTE, random_state=RANDOM_STATE)["id_source"])
    selection["double_annotation"] = selection["id_source"].isin(ids_double)

    # On mélange l'ordre : sinon les avis arriveraient groupés par note,
    # et l'annotateur devinerait la note au lieu de lire le texte.
    selection = selection.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    # Contrôles : si l'un d'eux échoue, le tirage n'est pas celui décrit dans la doc.
    assert len(selection) == 50 and selection["id_source"].is_unique
    assert not selection["id_source"].isin(ids_few_shot).any(), "un avis du few-shot est dans le jeu d'évaluation"
    assert (selection["secteur_regex"] == "").sum() == 5 * SANS_SECTEUR_PAR_NOTE
    assert set(selection["rating"]) == {1, 2, 3, 4, 5}
    assert selection["double_annotation"].sum() == 5 * DOUBLE_PAR_NOTE

    fichiers = [DOSSIER / nom for nom in ("selection.csv", "annotateur_A.csv", "annotateur_B.csv")]
    deja_la = [f.name for f in fichiers if f.exists()]
    if deja_la:
        raise SystemExit(f"Fichiers déjà présents, rien n'est écrasé : {deja_la}. Supprimez-les pour refaire le tirage.")
    DOSSIER.mkdir(exist_ok=True)

    ecrire_csv_excel(selection[["id_source", "text", "rating", "secteur_regex", "double_annotation"]], fichiers[0])

    # Les fichiers des annotateurs ne montrent que le texte : ni la note, ni le secteur regex,
    # ni la marque « double ». L'annotateur juge comme le LLM, sur le texte seul.
    a_remplir = selection[["id_source", "text"]].copy()
    for champ in CHAMPS_A_REMPLIR:
        a_remplir[champ] = ""
    ecrire_csv_excel(a_remplir, fichiers[1])
    ecrire_csv_excel(a_remplir[selection["double_annotation"]], fichiers[2])

    print(f"50 avis tirés ({(selection['secteur_regex'] == '').sum()} sans secteur écrit), dont 15 en double annotation.")
    print("Notes :", selection["rating"].value_counts().sort_index().to_dict())
    print("Secteurs (regex) :", selection["secteur_regex"].replace("", "(absent)").value_counts().to_dict())
    print(f"Fichiers écrits dans {DOSSIER}")


if __name__ == "__main__":
    main()
