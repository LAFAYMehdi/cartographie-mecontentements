"""Transformation d'une fiche structurée en vecteur numérique (étape 7).

K-Means et la CAH calculent des distances : il faut des nombres. La classe
`VecteurFiche` suit l'interface scikit-learn (fit / transform), ce qui permet de
la mettre dans un `Pipeline` et de sauvegarder encodage et modèle ensemble. Elle
est définie ici, dans `src/`, pour que joblib la retrouve au chargement.

Les colonnes produites :
- une colonne 0/1 par famille d'aspects (un avis en a de 1 à 4) ;
- en option, une colonne 0/1 par ton et une colonne pour la gravité ;
- en option, une colonne 0/1 par secteur.

Les listes de valeurs viennent du schéma et non des données : un avis nouveau a
toujours le même nombre de colonnes, même s'il contient une valeur rare.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.schema import FAMILLES, Secteur, Ton

ASPECTS = list(FAMILLES)
TONS = list(Ton.__args__)
SECTEURS = list(Secteur.__args__)
ECHELLES = ("0-1", "standardisee")


class VecteurFiche(TransformerMixin, BaseEstimator):
    """Encode un DataFrame de fiches (colonnes aspects, ton, gravite, secteur).

    avec_ton_gravite : False pour regrouper sur les seuls aspects.
    echelle_gravite :
    - "0-1" : (gravité - 1) / 4, du même ordre de grandeur que les colonnes 0/1 ;
    - "standardisee" : (gravité - moyenne) / écart type.
    """

    def __init__(self, avec_secteur: bool = False, avec_ton_gravite: bool = True,
                 echelle_gravite: str = "0-1"):
        self.avec_secteur = avec_secteur
        self.avec_ton_gravite = avec_ton_gravite
        self.echelle_gravite = echelle_gravite

    def fit(self, fiches: pd.DataFrame, y=None):
        if self.echelle_gravite not in ECHELLES:
            raise ValueError(f"echelle_gravite doit valoir {ECHELLES}")
        # Seule la standardisation apprend quelque chose des données.
        self.moyenne_gravite_ = float(fiches["gravite"].mean())
        self.ecart_gravite_ = float(fiches["gravite"].std(ddof=0)) or 1.0
        return self

    def transform(self, fiches: pd.DataFrame) -> np.ndarray:
        aspects = [[float(a in set(liste)) for a in ASPECTS] for liste in fiches["aspects"]]
        tons = [[float(ton == t) for t in TONS] for ton in fiches["ton"]]
        gravite = fiches["gravite"].to_numpy(dtype=float)
        if self.echelle_gravite == "0-1":
            gravite = (gravite - 1) / 4
        else:
            gravite = (gravite - self.moyenne_gravite_) / self.ecart_gravite_
        blocs = [np.array(aspects)]
        if self.avec_ton_gravite:
            blocs += [np.array(tons), gravite.reshape(-1, 1)]
        if self.avec_secteur:
            blocs.append(np.array([[float(s == x) for x in SECTEURS] for s in fiches["secteur"]]))
        return np.hstack(blocs)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        noms = list(ASPECTS)
        if self.avec_ton_gravite:
            noms += [f"ton_{t}" for t in TONS] + ["gravite"]
        if self.avec_secteur:
            noms += [f"secteur_{s}" for s in SECTEURS]
        return np.array(noms, dtype=object)
