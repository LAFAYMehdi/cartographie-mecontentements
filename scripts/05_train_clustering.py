"""Étape 7 : clustering des 1 000 fiches et expérience prédictive.

Ce que fait le script :
1. compare 12 variantes (K-Means ou CAH, sans ou avec secteur, aspects seuls ou
   avec ton et gravité) pour k = 2 à 12 : inertie, silhouette, stabilité, lien avec
   le secteur et avec le ton ;
2. trace le coude et les courbes ;
3. avec --k, entraîne le modèle retenu, le sauvegarde dans models/pipeline.joblib
   et trace les groupes en 2D (ACP).

Lancement depuis la racine du dépôt :
    python scripts/05_train_clustering.py            # compare, ne sauvegarde pas
    python scripts/05_train_clustering.py --k 6      # compare puis sauvegarde le modèle retenu
"""
import argparse
import sys
from itertools import product
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import joblib
import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on enregistre directement les figures en PNG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.features import VecteurFiche

DATA = RACINE / "data"
RESULTATS = RACINE / "results"
MODELES = RACINE / "models"
GRAINE = 42
VALEURS_K = range(2, 13)
NB_DECOUPAGES = 10  # nombre de découpages 80/20 pour la stabilité


def creer_modele(algo: str, k: int):
    if algo == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=GRAINE)
    return AgglomerativeClustering(n_clusters=k, linkage="ward")


def affecter(modele, x_appris: np.ndarray, x_nouveau: np.ndarray) -> np.ndarray:
    """Range des avis non vus. La CAH n'a pas de `predict` : on prend le centre le plus proche."""
    if hasattr(modele, "predict"):
        return modele.predict(x_nouveau)
    centres = np.array([x_appris[modele.labels_ == g].mean(axis=0) for g in range(modele.n_clusters)])
    distances = ((x_nouveau[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1)


def sur_avis_tenus(fiches: pd.DataFrame, algo: str, k: int, options: dict) -> tuple[float, float]:
    """Mesures sur des avis tenus à part : (ARI moyen, silhouette moyenne).

    On apprend sur 80 % des avis et on range les 20 % restants, puis on compare à
    un clustering refait sur ces 20 % seuls. ARI = 1 : mêmes groupes ; 0 : hasard.
    La silhouette est calculée sur ces 20 %, avec les groupes du modèle appris sans eux.
    """
    scores, silhouettes = [], []
    for graine in range(NB_DECOUPAGES):
        appris, tenu = train_test_split(fiches, test_size=0.2, random_state=graine)
        vecteur = VecteurFiche(**options).fit(appris)
        x_appris, x_tenu = vecteur.transform(appris), vecteur.transform(tenu)
        ranges = affecter(creer_modele(algo, k).fit(x_appris), x_appris, x_tenu)
        refaits = creer_modele(algo, k).fit(x_tenu).labels_
        scores.append(adjusted_rand_score(refaits, ranges))
        silhouettes.append(silhouette_score(x_tenu, ranges))
    return float(np.mean(scores)), float(np.mean(silhouettes))


# Les trois jeux de variables comparés.
VARIABLES = {
    "aspects": {"avec_ton_gravite": False},
    "aspects+ton+gravite (0-1)": {"avec_ton_gravite": True, "echelle_gravite": "0-1"},
    "aspects+ton+gravite (standardisee)": {"avec_ton_gravite": True, "echelle_gravite": "standardisee"},
}


def comparer(fiches: pd.DataFrame) -> pd.DataFrame:
    lignes = []
    for algo, avec_secteur, variables in product(("kmeans", "cah"), (False, True), VARIABLES):
        options = {"avec_secteur": avec_secteur, **VARIABLES[variables]}
        x = VecteurFiche(**options).fit_transform(fiches)
        print(f"{algo} | secteur={avec_secteur} | {variables}", flush=True)
        for k in VALEURS_K:
            modele = creer_modele(algo, k).fit(x)
            labels = modele.labels_
            inertie = sum(((x[labels == g] - x[labels == g].mean(axis=0)) ** 2).sum() for g in range(k))
            ari, silhouette_tenue = sur_avis_tenus(fiches, algo, k, options)
            lignes.append({
                "algo": algo,
                "secteur": "avec" if avec_secteur else "sans",
                "variables": variables,
                "k": k,
                "inertie": inertie,
                "silhouette": silhouette_score(x, labels),
                "silhouette_tenue": silhouette_tenue,
                "stabilite_ari": ari,
                "nmi_secteur": normalized_mutual_info_score(fiches["secteur"], labels),
                "nmi_ton": normalized_mutual_info_score(fiches["ton"], labels),
                "plus_petit_groupe": int(np.bincount(labels).min()),
            })
    return pd.DataFrame(lignes)


def tracer_courbes(resultats: pd.DataFrame) -> None:
    mesures = [
        ("inertie", "Inertie (coude)"),
        ("silhouette", "Silhouette"),
        ("stabilite_ari", "Stabilité (ARI)"),
        ("nmi_ton", "Lien avec le ton (NMI)"),
        ("nmi_secteur", "Lien avec le secteur (NMI)"),
    ]
    couleurs = dict(zip(VARIABLES, ("tab:green", "tab:blue", "tab:orange")))
    figure, axes = plt.subplots(3, 2, figsize=(13, 13))
    for axe, (colonne, titre) in zip(axes.flat, mesures):
        for (algo, secteur, variables), groupe in resultats.groupby(["algo", "secteur", "variables"]):
            axe.plot(
                groupe["k"], groupe[colonne], marker=".",
                color=couleurs[variables],
                linestyle="-" if algo == "kmeans" else "--",
                alpha=1.0 if secteur == "sans" else 0.4,
                label=f"{algo}, {secteur} secteur, {variables}",
            )
        axe.set_title(titre)
        axe.set_xlabel("k (nombre de groupes)")
    axes.flat[5].axis("off")
    axes.flat[5].legend(*axes.flat[0].get_legend_handles_labels(), fontsize=9, loc="center")
    figure.tight_layout()
    figure.savefig(RESULTATS / "etape7_choix_k.png", dpi=130)
    plt.close(figure)


def contre_exemple(fiches: pd.DataFrame) -> None:
    """Le clustering qu'on n'a pas retenu (avec ton et gravité, k = 4), pour la démonstration.

    On enregistre le nombre d'avis de chaque ton dans chaque groupe : l'application
    l'affiche sans réentraîner quoi que ce soit.
    """
    x = VecteurFiche(**VARIABLES["aspects+ton+gravite (0-1)"]).fit_transform(fiches)
    groupes = pd.Series(creer_modele("kmeans", 4).fit(x).labels_, name="groupe")
    pd.crosstab(groupes, fiches["ton"].to_numpy()).to_csv(RESULTATS / "etape7_avec_ton.csv", sep=";")


def entrainer_et_sauvegarder(fiches: pd.DataFrame, k: int, options: dict) -> None:
    """Entraîne le Pipeline K-Means retenu (K-Means sait ranger un nouvel avis) et le sauvegarde."""
    pipeline = Pipeline([("vecteur", VecteurFiche(**options)), ("modele", creer_modele("kmeans", k))])
    pipeline.fit(fiches)
    labels = pipeline.predict(fiches)
    MODELES.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODELES / "pipeline.joblib")
    fiches.assign(groupe=labels).to_parquet(DATA / "fiches_groupes.parquet", index=False)

    acp = PCA(n_components=2, random_state=GRAINE)
    points = acp.fit_transform(pipeline.named_steps["vecteur"].transform(fiches))
    # Beaucoup de fiches ont le même vecteur : un léger bruit évite qu'elles se cachent.
    points = points + np.random.default_rng(GRAINE).normal(0, 0.03, points.shape)
    figure, axe = plt.subplots(figsize=(9, 7))
    for g in range(k):
        axe.scatter(*points[labels == g].T, s=12, alpha=0.6, label=f"groupe {g} ({(labels == g).sum()})")
    part = acp.explained_variance_ratio_
    axe.set_xlabel(f"axe 1 ({part[0]:.0%} de la variance)")
    axe.set_ylabel(f"axe 2 ({part[1]:.0%} de la variance)")
    axe.set_title(f"ACP des fiches, K-Means k = {k}")
    axe.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(RESULTATS / "etape7_acp.png", dpi=130)
    plt.close(figure)

    print(f"\nModèle sauvegardé dans models/pipeline.joblib (k = {k})")
    for g in range(k):
        groupe = fiches[labels == g]
        familles = groupe["aspects"].explode().value_counts().head(3)
        print(
            f"groupe {g} : {len(groupe)} avis, gravité {groupe['gravite'].mean():.1f}, "
            f"ton {groupe['ton'].mode()[0]}, "
            + ", ".join(f"{f} {n / len(groupe):.0%}" for f, n in familles.items())
        )


def main() -> None:
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parseur.add_argument("--k", type=int, help="nombre de groupes du modèle à sauvegarder")
    parseur.add_argument("--avec-secteur", action="store_true", help="modèle sauvegardé avec le secteur")
    parseur.add_argument("--variables", choices=list(VARIABLES), default="aspects",
                         help="variables du modèle sauvegardé")
    arguments = parseur.parse_args()

    fiches = pd.read_parquet(DATA / "fiches.parquet")
    RESULTATS.mkdir(exist_ok=True)
    resultats = comparer(fiches)
    resultats.round(3).to_csv(RESULTATS / "etape7_comparaison.csv", sep=";", index=False)
    tracer_courbes(resultats)
    contre_exemple(fiches)

    if arguments.k:
        options = {"avec_secteur": arguments.avec_secteur, **VARIABLES[arguments.variables]}
        entrainer_et_sauvegarder(fiches, arguments.k, options)


if __name__ == "__main__":
    main()
