"""Étape 2 : téléchargement du jeu BenGaia/avis-clients et tirage de l'échantillon.

Source : https://huggingface.co/datasets/BenGaia/avis-clients (licence CC BY 4.0).
Le dépôt ne contient qu'un fichier JSONL ; on prend la conversion Parquet
automatique de Hugging Face, figée à une révision précise pour la reproductibilité.

Sorties :
- data/avis_clients.parquet : copie du jeu complet (15 000 avis, ~700 Ko) ;
- data/sample.parquet       : ~1 000 avis négatifs, échantillon stratifié secteur x note ;
- data/aspects_bruts.csv    : aspects bruts des avis négatifs et leur fréquence.

Aucun appel au LLM. Lancement : python scripts/01_prepare_data.py
"""
import re
import shutil
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parent.parent / "data"
SOURCE = DATA / "avis_clients.parquet"
REPO = "BenGaia/avis-clients"
# Commit de la branche refs/convert/parquet utilisée (vérifié le 01/12/2026).
REVISION = "c9da9064012d592bf56830dd3c4516d0e9250b9c"

NOTE_MAX = 5           # avis négatifs : note de 1 à 5 sur 10
TAILLE_ECHANTILLON = 1000
RANDOM_STATE = 42

SECTEUR_RE = r"pour ce service \(([^)]+)\)"
# Les avis sont générés par gabarit : « <ouverture>. aspect qualif ; aspect qualif. <phrases> ».
QUALIFICATIFS_RE = r" (?:mal géré|décevant|problématique|correct mais pas parfait|correct mais peut s’améliorer)$"


def charger_source() -> pd.DataFrame:
    if not SOURCE.exists():
        chemin = hf_hub_download(REPO, "default/train/0000.parquet", repo_type="dataset", revision=REVISION)
        DATA.mkdir(exist_ok=True)
        shutil.copy(chemin, SOURCE)
    return pd.read_parquet(SOURCE)


def extraire_aspects(texte: str) -> list[str]:
    """Aspects bruts du 2e segment de l'avis, qualificatif retiré."""
    segments = texte.split(". ", 2)
    if len(segments) < 2:
        return []
    return [re.sub(QUALIFICATIFS_RE, "", a).strip() for a in segments[1].split(" ; ")]


def main() -> None:
    df = charger_source()
    assert {"text", "rating"} <= set(df.columns), df.columns
    # Secteur lu par regex : sert uniquement à stratifier et explorer, pas de vérité terrain.
    df["secteur_regex"] = df["text"].str.extract(SECTEUR_RE)[0].fillna("")
    df["aspects_bruts"] = df["text"].map(extraire_aspects)

    negatifs = df[df["rating"] <= NOTE_MAX].reset_index(names="id_source")
    strate = negatifs["secteur_regex"].replace("", "(sans secteur)") + "|" + negatifs["rating"].astype(str)
    echantillon, _ = train_test_split(
        negatifs, train_size=TAILLE_ECHANTILLON, stratify=strate, random_state=RANDOM_STATE
    )
    echantillon = echantillon.sort_values("id_source")
    echantillon[["id_source", "text", "rating", "secteur_regex"]].to_parquet(DATA / "sample.parquet", index=False)

    aspects = (
        negatifs.explode("aspects_bruts")
        .groupby("aspects_bruts")
        .agg(
            frequence=("rating", "size"),
            secteurs=("secteur_regex", lambda s: "|".join(sorted(set(s) - {""}))),
        )
        .rename_axis("aspect_brut")
        .sort_values(["frequence", "aspect_brut"], ascending=[False, True])
    )
    aspects.to_csv(DATA / "aspects_bruts.csv", encoding="utf-8")

    # Contrôles : chaque avis négatif a 2 à 4 aspects, l'échantillon respecte les proportions.
    assert negatifs["aspects_bruts"].str.len().between(2, 4).all()
    assert len(echantillon) == TAILLE_ECHANTILLON
    print(f"{len(df)} avis, {len(negatifs)} négatifs (note <= {NOTE_MAX}), échantillon : {len(echantillon)}")
    print(f"Secteur entre parenthèses : {(df['secteur_regex'] != '').mean():.1%} des avis")
    print(f"{len(aspects)} aspects bruts distincts dans les avis négatifs")
    print("Notes dans l'échantillon :", echantillon["rating"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
