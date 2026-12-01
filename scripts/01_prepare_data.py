"""Étape 2 : téléchargement du jeu BenGaia/avis-clients et tirage de l'échantillon.

Source : https://huggingface.co/datasets/BenGaia/avis-clients (licence CC BY 4.0).
Le dépôt Hugging Face ne contient qu'un fichier JSONL. Hugging Face publie aussi
une conversion automatique en Parquet (branche « refs/convert/parquet ») : c'est
elle qu'on télécharge, car le Parquet se lit directement avec pandas et garde
les types des colonnes.

Ce que fait le script, dans l'ordre :
1. télécharge le jeu complet (15 000 avis) s'il n'est pas déjà dans data/ ;
2. lit le secteur entre parenthèses avec une regex (colonne secteur_regex) ;
3. découpe chaque avis pour lister ses aspects (« débit », « literie »…) ;
4. garde les avis négatifs (note <= 5) ;
5. tire 1 000 avis en respectant les proportions secteur x note (stratification) ;
6. écrit l'échantillon et la liste des aspects avec leur fréquence.

Sorties :
- data/avis_clients.parquet : copie du jeu complet (15 000 avis, ~700 Ko) ;
- data/sample.parquet       : 1 000 avis négatifs, échantillon stratifié secteur x note ;
- data/aspects_bruts.csv    : aspects bruts des avis négatifs et leur fréquence.

Aucun appel au LLM. Lancement depuis la racine du dépôt :
    python scripts/01_prepare_data.py
Le résultat est identique à chaque exécution (révision et hasard figés).
"""
import re
import shutil
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split

# Chemin absolu de data/, calculé depuis ce fichier : le script marche
# quel que soit le dossier depuis lequel on le lance.
DATA = Path(__file__).resolve().parent.parent / "data"
SOURCE = DATA / "avis_clients.parquet"
REPO = "BenGaia/avis-clients"
# Identifiant exact du commit de la branche refs/convert/parquet (vérifié le 01/12/2026).
# Figer la révision garantit qu'on télécharge toujours le même fichier,
# même si l'auteur modifie son jeu plus tard : c'est la reproductibilité.
REVISION = "c9da9064012d592bf56830dd3c4516d0e9250b9c"

# Le projet porte sur les mécontentements : on garde les notes 1 à 5 sur 10,
# soit 7 500 avis. Limite connue : la note 5 contient des avis mitigés.
NOTE_MAX = 5
# 1 000 avis : assez pour un clustering, et compatible avec les quotas
# gratuits des API LLM (environ 1 000 requêtes par jour chez Groq).
TAILLE_ECHANTILLON = 1000
# Graine du générateur aléatoire : relancer le script redonne exactement
# les mêmes 1 000 avis, pour les deux membres du binôme et pour le correcteur.
RANDOM_STATE = 42

# Repère « pour ce service (hôtel) » et capture le texte entre parenthèses.
#   \(      : parenthèse ouvrante littérale (échappée, car « ( » ouvre un groupe en regex)
#   ([^)]+) : groupe capturé = un ou plusieurs caractères qui ne sont pas « ) »
#   \)      : parenthèse fermante littérale
SECTEUR_RE = r"pour ce service \(([^)]+)\)"

# Les avis sont générés par un gabarit :
#   « <ouverture>. aspect qualificatif ; aspect qualificatif. <phrases génériques> »
# Dans les avis négatifs, le qualificatif est toujours l'un de ces 5 textes.
# La regex le repère en fin de chaîne ($) pour l'enlever et garder l'aspect seul.
# (?:...) est un groupe non capturant : il sert seulement à écrire l'alternative « | ».
QUALIFICATIFS_RE = r" (?:mal géré|décevant|problématique|correct mais pas parfait|correct mais peut s’améliorer)$"


def charger_source() -> pd.DataFrame:
    """Renvoie le jeu complet ; le télécharge seulement s'il n'est pas déjà dans data/."""
    if not SOURCE.exists():
        # hf_hub_download place le fichier dans le cache Hugging Face et renvoie son chemin.
        chemin = hf_hub_download(REPO, "default/train/0000.parquet", repo_type="dataset", revision=REVISION)
        DATA.mkdir(exist_ok=True)
        shutil.copy(chemin, SOURCE)
    return pd.read_parquet(SOURCE)


def extraire_aspects(texte: str) -> list[str]:
    """Liste les aspects bruts d'un avis, sans leur qualificatif.

    Exemple :
        « Très déçu pour ce service (hôtel). chambre mal géré ; literie décevant. Plus jamais. »
        -> ["chambre", "literie"]
    """
    # On coupe aux « . » au plus 2 fois : [ouverture, liste d'aspects, reste du texte].
    segments = texte.split(". ", 2)
    if len(segments) < 2:
        return []
    # Les aspects sont séparés par « ; ». On retire le qualificatif de chacun.
    return [re.sub(QUALIFICATIFS_RE, "", a).strip() for a in segments[1].split(" ; ")]


def main() -> None:
    df = charger_source()
    # Vérifie les colonnes réelles : la fiche du jeu annonce à tort « input »/« output ».
    assert {"text", "rating"} <= set(df.columns), df.columns

    # Secteur lu par regex, chaîne vide si l'avis n'a pas de parenthèses (20 % des avis).
    # Il sert uniquement à stratifier et à explorer : c'est le LLM qui devra trouver
    # le secteur à l'étape 3, et cette regex servira de base de comparaison à l'étape 5.
    df["secteur_regex"] = df["text"].str.extract(SECTEUR_RE)[0].fillna("")
    df["aspects_bruts"] = df["text"].map(extraire_aspects)

    # reset_index(names="id_source") garde la position d'origine de chaque avis
    # dans le jeu complet, pour pouvoir le retrouver plus tard.
    negatifs = df[df["rating"] <= NOTE_MAX].reset_index(names="id_source")

    # Échantillon stratifié : chaque strate (couple secteur x note, ex. « hôtel|3 »)
    # garde dans l'échantillon la même proportion que dans les 7 500 avis négatifs.
    # Un tirage au hasard simple pourrait, par malchance, sous-représenter un secteur.
    # Les avis sans parenthèses forment leur propre strate « (sans secteur) » :
    # ce sont les cas où le LLM doit vraiment deviner le secteur, on veut les garder.
    strate = negatifs["secteur_regex"].replace("", "(sans secteur)") + "|" + negatifs["rating"].astype(str)
    # train_test_split sert d'habitude à séparer entraînement et test. Ici on l'utilise
    # pour son option stratify : on garde la partie « train » (1 000 avis) et on jette le reste.
    echantillon, _ = train_test_split(
        negatifs, train_size=TAILLE_ECHANTILLON, stratify=strate, random_state=RANDOM_STATE
    )
    echantillon = echantillon.sort_values("id_source")
    echantillon[["id_source", "text", "rating", "secteur_regex"]].to_parquet(DATA / "sample.parquet", index=False)

    # Fréquence de chaque aspect dans les avis négatifs.
    # explode() crée une ligne par aspect : un avis à 3 aspects devient 3 lignes.
    aspects = (
        negatifs.explode("aspects_bruts")
        .groupby("aspects_bruts")
        .agg(
            frequence=("rating", "size"),
            # Secteurs où l'aspect apparaît (les avis sans secteur sont ignorés ici).
            secteurs=("secteur_regex", lambda s: "|".join(sorted(set(s) - {""}))),
        )
        .rename_axis("aspect_brut")
        .sort_values(["frequence", "aspect_brut"], ascending=[False, True])
    )
    aspects.to_csv(DATA / "aspects_bruts.csv", encoding="utf-8")

    # Contrôles : le script s'arrête avec une erreur si une hypothèse est fausse,
    # au lieu de produire des données fausses sans prévenir.
    # 2 à 4 aspects par avis négatif : sinon le découpage du gabarit a échoué.
    assert negatifs["aspects_bruts"].str.len().between(2, 4).all()
    assert len(echantillon) == TAILLE_ECHANTILLON
    print(f"{len(df)} avis, {len(negatifs)} négatifs (note <= {NOTE_MAX}), échantillon : {len(echantillon)}")
    print(f"Secteur entre parenthèses : {(df['secteur_regex'] != '').mean():.1%} des avis")
    print(f"{len(aspects)} aspects bruts distincts dans les avis négatifs")
    print("Notes dans l'échantillon :", echantillon["rating"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
