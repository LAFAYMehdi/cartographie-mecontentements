"""Étape 6 : extraction en lot, une fiche par avis pour les 1 000 avis de data/sample.parquet.

Configuration retenue à l'étape 5 : few-shot, température 0, sortie `json_schema`
(les deux derniers réglages sont fixés dans src/llm.py).

Ce que fait le script, dans l'ordre :
1. lit l'échantillon et les avis déjà traités (data/fiches.jsonl et data/fiches_echecs.jsonl) ;
2. pour chaque avis restant, appelle le LLM via `appeler_llm` (src/llm.py : pause,
   erreurs 429, chronométrage) et écrit le résultat TOUT DE SUITE :
   - fiche valide           -> une ligne dans data/fiches.jsonl ;
   - échec (fiche invalide après 3 tentatives, ou erreur réseau persistante)
                            -> une ligne dans data/fiches_echecs.jsonl, et on continue ;
3. assemble data/fiches.parquet : id_source, text, rating, puis les champs de la fiche.

Reprise : si le script s'arrête (coupure, quota, Ctrl+C), il suffit de le relancer.
Les avis déjà présents dans l'un des deux fichiers jsonl sont sautés.
Pour retenter les échecs, supprimer data/fiches_echecs.jsonl et relancer.

Lancement depuis la racine du dépôt, avec un fichier .env rempli :
    python scripts/02_extract.py
Durée attendue pour 1 000 avis : environ 15 minutes sans pause (0,85 s par appel),
environ 40 minutes avec la pause de 1,5 s de l'étape 5 (voir PAUSE_ENTRE_APPELS_S).
"""
import json
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import pandas as pd
from openai import APIError

from src.config import LLM_MODEL
from src.llm import PAUSE_ENTRE_APPELS_S, QuotaDepasse, appeler_llm

ECHANTILLON = RACINE / "data" / "sample.parquet"
FICHES_JSONL = RACINE / "data" / "fiches.jsonl"
ECHECS_JSONL = RACINE / "data" / "fiches_echecs.jsonl"
FICHES_PARQUET = RACINE / "data" / "fiches.parquet"

MODE = "few_shot"  # gagnant de l'étape 5 (Jaccard familles 0,73 contre 0,55)
# Quota toujours dépassé après les attentes d'appeler_llm (environ 1 min 30) :
# on fait une longue pause puis on retente le même avis, plutôt que d'arrêter le lot.
ATTENTE_QUOTA_S = 300


def lire_jsonl(chemin: Path) -> list[dict]:
    """Lit un fichier JSON Lines (un objet JSON par ligne) ; liste vide s'il n'existe pas."""
    if not chemin.exists():
        return []
    return [json.loads(ligne) for ligne in chemin.read_text(encoding="utf-8").splitlines() if ligne]


def ajouter_ligne(chemin: Path, ligne: dict) -> None:
    """Ajoute une ligne à un fichier jsonl et l'écrit sur le disque immédiatement.

    On ouvre le fichier en mode "a" (ajout) à chaque fois : si le script est tué
    juste après, la ligne est déjà sauvée et ne sera pas refaite à la reprise.
    """
    with chemin.open("a", encoding="utf-8") as fichier:
        fichier.write(json.dumps(ligne, ensure_ascii=False) + "\n")


def extraire_une(texte: str) -> dict:
    """Appelle le LLM pour un avis ; ne s'arrête que sur une réponse ou un vrai échec.

    Trois issues possibles :
    - fiche valide : resultat["fiche"] est un dictionnaire ;
    - fiche invalide après 3 tentatives : resultat["fiche"] vaut None (géré par appeler_llm) ;
    - erreur réseau ou serveur (APIError) après les 5 essais automatiques du SDK :
      on la transforme en échec, pour ne pas arrêter les 999 autres avis.
    Le quota dépassé (QuotaDepasse) n'est PAS un échec : on attend et on recommence.
    """
    while True:
        try:
            return appeler_llm(texte, MODE)
        except QuotaDepasse:
            print(f"  Quota toujours dépassé, pause de {ATTENTE_QUOTA_S // 60} min.", flush=True)
            time.sleep(ATTENTE_QUOTA_S)
        except APIError as erreur:
            return {"fiche": None, "erreur": f"{type(erreur).__name__} : {erreur}"}


def formater_duree(secondes: float) -> str:
    """12345 -> « 3 h 25 min 45 s », pour une ligne de progression lisible."""
    minutes, secondes = divmod(int(secondes), 60)
    heures, minutes = divmod(minutes, 60)
    return f"{heures} h {minutes:02d} min {secondes:02d} s" if heures else f"{minutes} min {secondes:02d} s"


assert formater_duree(3725) == "1 h 02 min 05 s" and formater_duree(65) == "1 min 05 s"


def extraire_lot(echantillon: pd.DataFrame) -> None:
    """Extrait les fiches des avis pas encore traités, en écrivant chaque résultat aussitôt."""
    deja_faits = {ligne["id_source"] for ligne in lire_jsonl(FICHES_JSONL) + lire_jsonl(ECHECS_JSONL)}
    a_faire = echantillon[~echantillon["id_source"].isin(deja_faits)]
    print(f"{len(deja_faits)} avis déjà traités, {len(a_faire)} à extraire.", flush=True)

    debut = time.perf_counter()
    for numero, avis in enumerate(a_faire.itertuples(), start=1):
        resultat = extraire_une(avis.text)
        ligne = {"id_source": avis.id_source, "modele": LLM_MODEL, "mode": MODE, **resultat}
        if resultat["fiche"] is not None:
            ajouter_ligne(FICHES_JSONL, ligne)
        else:
            ajouter_ligne(ECHECS_JSONL, ligne)
            print(f"  Échec pour l'avis {avis.id_source} : {resultat['erreur'][:100]}", flush=True)

        # Temps restant estimé = durée moyenne par avis depuis le lancement x avis restants.
        # La moyenne inclut les pauses et les attentes 429 : c'est le vrai rythme.
        ecoule = time.perf_counter() - debut
        restant = ecoule / numero * (len(a_faire) - numero)
        print(f"[{numero}/{len(a_faire)}] id {avis.id_source} | écoulé {formater_duree(ecoule)} "
              f"| reste environ {formater_duree(restant)}", flush=True)
        time.sleep(PAUSE_ENTRE_APPELS_S)


def ecrire_parquet(echantillon: pd.DataFrame) -> pd.DataFrame:
    """Assemble avis + fiche dans data/fiches.parquet (une ligne par fiche valide).

    `pd.json_normalize` met chaque champ de la fiche dans sa propre colonne
    (fiche.secteur -> secteur…). Les listes (aspects, aspects_bruts) restent des
    listes : Parquet sait les stocker, contrairement au CSV.
    """
    lignes = lire_jsonl(FICHES_JSONL)
    fiches = pd.DataFrame({"id_source": [ligne["id_source"] for ligne in lignes]})
    fiches = fiches.join(pd.json_normalize([ligne["fiche"] for ligne in lignes]))
    # Une ligne par id_source, même si le jsonl contenait un doublon (relance pendant un appel).
    fiches = fiches.drop_duplicates("id_source", keep="last")
    table = echantillon[["id_source", "text", "rating"]].merge(fiches, on="id_source", how="inner")
    table.to_parquet(FICHES_PARQUET, index=False)
    return table


def main() -> None:
    echantillon = pd.read_parquet(ECHANTILLON)
    assert echantillon["id_source"].is_unique
    extraire_lot(echantillon)
    table = ecrire_parquet(echantillon)
    nb_echecs = len(lire_jsonl(ECHECS_JSONL))
    print(f"\n{len(table)} fiches valides écrites dans {FICHES_PARQUET.relative_to(RACINE)}, "
          f"{nb_echecs} échec(s) dans {ECHECS_JSONL.relative_to(RACINE)}.")


if __name__ == "__main__":
    main()
