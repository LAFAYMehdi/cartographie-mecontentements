"""Démonstration de l'étape 3 : extrait 3 avis en zero-shot puis en few-shot et affiche les fiches.

Lancement (depuis la racine du projet, avec un fichier .env rempli) :
    python scripts/02a_demo_extraction.py

Coût : 6 appels au LLM (3 avis x 2 modes).
"""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import pandas as pd

from src.llm import EXEMPLES, extraire_fiche

complet = pd.read_parquet(RACINE / "data" / "avis_clients.parquet")
echantillon = pd.read_parquet(RACINE / "data" / "sample.parquet")

# Vérifications sur les exemples few-shot :
# - ils doivent venir du jeu complet, texte identique (pas d'avis inventé) ;
# - ils ne doivent PAS être dans l'échantillon, sinon ils fuiraient dans le jeu
#   d'évaluation de l'étape 4 et le few-shot serait avantagé injustement.
for exemple in EXEMPLES:
    assert complet.loc[exemple["id_source"], "text"] == exemple["texte"], exemple["id_source"]
    assert exemple["id_source"] not in set(echantillon["id_source"]), exemple["id_source"]

# Trois avis variés de l'échantillon : secteur écrit entre parenthèses,
# secteur à déduire, avis mitigé (note 5). Les positions sont fixes pour que la
# démo soit reproductible.
avis_choisis = [
    echantillon[echantillon["secteur_regex"] != ""].iloc[0],
    echantillon[echantillon["secteur_regex"] == ""].iloc[0],
    echantillon[echantillon["rating"] == 5].iloc[1],
]

for avis in avis_choisis:
    print("=" * 80)
    print(f"Avis {avis['id_source']} (note {avis['rating']}/10) :\n{avis['text']}\n")
    for mode in ("zero_shot", "few_shot"):
        fiche = extraire_fiche(avis["text"], mode=mode)
        print(f"[{mode}] {fiche.model_dump_json(indent=None)}")
