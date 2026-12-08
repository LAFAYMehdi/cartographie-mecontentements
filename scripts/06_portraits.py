"""Étape 8 : portrait de chacun des groupes trouvés à l'étape 7.

Lit data/fiches_groupes.parquet et models/pipeline.joblib, n'appelle pas le LLM.
Pour chaque groupe : effectif, familles d'aspects, secteurs, ton, gravité, note et
3 avis représentatifs. Le tout est écrit dans models/portraits.json, que
l'application chargera au démarrage.

Les noms et résumés (NOMS) sont rédigés à partir de ces chiffres. Comme la
numérotation des groupes peut changer si le modèle est réentraîné, chaque nom
indique la famille qui doit dominer son groupe, et le script le vérifie.

Lancement depuis la racine du dépôt :
    python scripts/06_portraits.py
"""
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import joblib
import numpy as np
import pandas as pd

DATA = RACINE / "data"
MODELES = RACINE / "models"
NB_EXEMPLES = 3

# numéro de groupe -> (familles qui doivent y dominer, nom, résumé)
NOMS = {
    0: ({"prix_facturation"}, "Prix et facturation",
        "Le client conteste ce qu'il paie, souvent avec un service client qui ne suit pas."),
    1: ({"qualite_prestation"}, "Prestation et confort décevants",
        "Le travail rendu est jugé insuffisant, parfois avec des lieux ou du matériel inconfortables."),
    2: ({"delai_disponibilite"}, "Attente sans information",
        "Délais ou indisponibilité, et le client ne sait pas où en est sa demande."),
    3: ({"fiabilite_technique"}, "Pannes techniques",
        "Application, réseau ou plateforme qui ne fonctionne pas, avec une aide jugée faible."),
    4: ({"qualite_produit"}, "Produit de mauvaise qualité",
        "Le bien acheté ou consommé ne convient pas."),
    5: ({"delai_disponibilite", "qualite_prestation"}, "Prestation tardive et mal faite",
        "Le client attend, puis le travail rendu ne le satisfait pas."),
}


def repartition(valeurs: pd.Series, total: int, limite: int | None = None) -> list[dict]:
    """Les valeurs les plus fréquentes, avec leur part du groupe (de 0 à 1)."""
    comptes = valeurs.value_counts()
    return [{"valeur": v, "part": round(int(n) / total, 3)} for v, n in comptes.head(limite).items()]


def exemples(groupe: pd.DataFrame, distances: np.ndarray) -> list[dict]:
    """Les avis les plus proches du centre, en changeant de secteur à chaque fois.

    Beaucoup de fiches ont le même vecteur, donc la même distance : sans la
    contrainte sur le secteur, on afficherait trois avis presque identiques.
    """
    tries = groupe.assign(distance=distances).sort_values(["distance", "id_source"])
    choisis = tries.drop_duplicates("secteur").head(NB_EXEMPLES)
    return [
        {"id_source": int(a.id_source), "secteur": a.secteur, "note": int(a.rating), "texte": a.text}
        for a in choisis.itertuples()
    ]


def portraits(fiches: pd.DataFrame, pipeline) -> list[dict]:
    # Distance de chaque avis à chaque centre de K-Means.
    vecteurs = pipeline.named_steps["vecteur"].transform(fiches)
    distances = pipeline.named_steps["modele"].transform(vecteurs)

    resultat = []
    for numero, groupe in fiches.groupby("groupe"):
        familles_attendues, nom, resume = NOMS[numero]
        taille = len(groupe)
        familles = repartition(groupe["aspects"].explode(), taille, 4)
        dominantes = {f["valeur"] for f in familles[: len(familles_attendues)]}
        assert dominantes == familles_attendues, (
            f"groupe {numero} : familles dominantes {dominantes}, le nom « {nom} » ne convient plus"
        )
        resultat.append({
            "groupe": int(numero),
            "nom": nom,
            "resume": resume,
            "effectif": taille,
            "familles": familles,
            "secteurs": repartition(groupe["secteur"], taille, 5),
            "tons": repartition(groupe["ton"], taille),
            "gravite_moyenne": round(float(groupe["gravite"].mean()), 2),
            "note_moyenne": round(float(groupe["rating"].mean()), 2),
            "exemples": exemples(groupe, distances[groupe.index, numero]),
        })
    return resultat


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    fiches = pd.read_parquet(DATA / "fiches_groupes.parquet").reset_index(drop=True)
    pipeline = joblib.load(MODELES / "pipeline.joblib")
    assert (pipeline.predict(fiches) == fiches["groupe"]).all(), (
        "fiches_groupes.parquet et pipeline.joblib ne correspondent pas : relancer l'étape 7"
    )
    assert set(fiches["groupe"]) == set(NOMS), "le nombre de groupes a changé : mettre NOMS à jour"

    resultat = portraits(fiches, pipeline)
    (MODELES / "portraits.json").write_text(
        json.dumps(resultat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    for p in resultat:
        print(f"\nGroupe {p['groupe']} — {p['nom']} ({p['effectif']} avis)")
        print(f"  gravité {p['gravite_moyenne']}, note {p['note_moyenne']}")
        for champ in ("familles", "secteurs", "tons"):
            print(f"  {champ} : " + ", ".join(f"{x['valeur']} {x['part']:.0%}" for x in p[champ]))
        for e in p["exemples"]:
            print(f"  - [{e['id_source']}] {e['texte']}")


if __name__ == "__main__":
    main()
