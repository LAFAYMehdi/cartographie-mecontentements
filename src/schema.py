"""Schéma de la fiche structurée que le LLM doit produire pour chaque avis.

Le modèle Pydantic `Fiche` sert à deux choses :
1. décrire au LLM le format attendu (son schéma JSON, avec les descriptions
   de chaque champ, est recopié dans le prompt) ;
2. vérifier la réponse du LLM : une valeur hors liste ou hors bornes lève
   une `ValidationError`, et `src/llm.py` redemande alors une réponse.

Les descriptions des champs ne sont pas décoratives : le LLM les lit. Avec un
prompt minimal, il mettait `qualite_produit` partout et donnait une gravité de 1
à un avis « À fuir » (voir README). Chaque définition ci-dessous est donc écrite
pour lever une ambiguïté précise.
"""
from typing import Literal

from pydantic import BaseModel, Field

# Les 25 secteurs du jeu BenGaia/avis-clients, relevés dans les parenthèses
# « pour ce service (...) » des avis (colonne `secteur_regex` de data/sample.parquet).
# Un `Literal` interdit au LLM d'inventer un secteur (« hôtellerie », « resto »…).
Secteur = Literal[
    "alimentaire",
    "application mobile",
    "assurance",
    "banque",
    "culture",
    "e-commerce",
    "hôtel",
    "immobilier",
    "livraison",
    "location de voiture",
    "logiciel/SaaS",
    "loisirs",
    "mode",
    "restaurant",
    "retail",
    "réparation",
    "santé",
    "service public",
    "transport",
    "télécom",
    "voyage/agence",
    "éducation/formation",
    "électroménager",
    "énergie",
    "événement",
]

# Les 12 familles d'aspects validées à l'étape 3, avec une définition d'une phrase.
# La correspondance « aspect brut -> famille » est dans data/correspondance_aspects.csv.
# Les définitions sont recopiées dans le prompt (voir src/llm.py).
FAMILLES = {
    "prix_facturation": "Montant payé ou réclamé : prix, tarif, frais, facture, devis, caution, honoraires.",
    "qualite_produit": "Caractéristiques d'un bien matériel acheté ou consommé : matières, taille, fraîcheur, plats, emballage, état du colis.",
    "qualite_prestation": "Qualité du travail rendu par un professionnel : diagnostic, pédagogie, animation, programmation, organisation, voyage vendu.",
    "delai_disponibilite": "Le client n'obtient pas le produit ou le service au moment voulu : délais, attente, retard, rupture de stock, pas de créneau ni de rendez-vous.",
    "service_client": "Aide apportée après un problème, souvent à distance : SAV, support, assistance, service client.",
    "personnel_accueil": "Attitude et conseils du personnel en contact direct : accueil, écoute, conseiller, livreur, service en salle.",
    "demarches_contrat": "Démarches administratives et conditions du contrat : dossier, garantie, retours, réservation, billetterie, assurance d'une location.",
    "communication_information": "Information donnée au client : clarté des explications, signalétique, mode d'emploi, suivi de commande.",
    "fiabilite_technique": "Pannes et dysfonctionnements d'un outil technique : application, plateforme, réseau, débit, box, mises à jour.",
    "confort_equipement": "Confort et état des lieux ou du matériel mis à disposition : chambre, literie, bruit, ambiance, ergonomie, véhicule, rayons.",
    "proprete_hygiene": "Saleté ou manque d'hygiène des lieux, du matériel ou des aliments.",
    "securite": "Risque pour la sécurité des personnes, des biens ou des données.",
}
Famille = Literal[
    "prix_facturation",
    "qualite_produit",
    "qualite_prestation",
    "delai_disponibilite",
    "service_client",
    "personnel_accueil",
    "demarches_contrat",
    "communication_information",
    "fiabilite_technique",
    "confort_equipement",
    "proprete_hygiene",
    "securite",
]

# Le ton décrit l'émotion exprimée (COMMENT le client parle), la gravité décrit
# l'importance du problème (CE QUI lui est arrivé). Les deux sont liés mais distincts.
# Pas de valeur « ironique » : aucun gabarit du jeu n'est ironique, la classe resterait vide.
# Pas de valeur « neutre » : un avis négatif n'est jamais neutre ; « mitige » couvre les avis nuancés.
Ton = Literal["mitige", "decu", "agace", "en_colere"]

ECHELLE_GRAVITE = """1 = gêne mineure : client globalement satisfait, petits défauts (« correct mais pas parfait »).
2 = expérience mitigée : problèmes réels mais l'ensemble reste acceptable (« je reste partagé », « à revoir »).
3 = mauvaise expérience : plusieurs problèmes nets, le client ne recommande pas.
4 = très mauvaise expérience : problèmes graves ou sans solution malgré des relances, le client déconseille fortement.
5 = inacceptable : rejet total (« à fuir », « une honte », « plus jamais ») ou préjudice grave décrit (danger, argent perdu)."""


class Fiche(BaseModel):
    """Fiche structurée extraite d'un avis client négatif ou mitigé."""

    secteur: Secteur = Field(
        description=(
            "Secteur d'activité concerné. S'il est écrit entre parenthèses dans l'avis, le reprendre ; "
            "sinon le déduire des aspects cités (ex. « débit », « box » -> télécom)."
        )
    )
    aspects: list[Famille] = Field(
        min_length=1,
        max_length=4,
        description=(
            "Familles d'aspects critiqués, de 1 à 4, sans doublon. Ranger chaque aspect cité dans la "
            "famille dont la définition correspond le mieux. qualite_produit ne concerne QUE les biens "
            "matériels ; un service rendu va dans qualite_prestation."
        ),
    )
    aspects_bruts: list[str] = Field(
        min_length=1,
        description=(
            "Aspects critiqués recopiés tels qu'écrits dans l'avis, en minuscules, SANS le qualificatif "
            "(« débit », pas « débit décevant »). Ne pas y mettre les phrases générales de l'avis."
        ),
    )
    ton: Ton = Field(
        description=(
            "Émotion exprimée. mitige : reconnaît du positif (« assez bien », « partagé ») ; "
            "decu : déception sans emportement (« décevant », « très déçu », « ne recommande pas ») ; "
            "agace : exaspération face à des problèmes répétés (« beaucoup de soucis », « à corriger rapidement ») ; "
            "en_colere : indignation ou rejet (« une honte », « passez votre chemin », « plus jamais »)."
        )
    )
    gravite: int = Field(
        ge=1,
        le=5,
        description="Gravité du mécontentement, de 1 à 5 :\n" + ECHELLE_GRAVITE,
    )


# Garde-fou : la liste du Literal et le dictionnaire des définitions doivent rester identiques.
assert set(Famille.__args__) == set(FAMILLES), "Famille et FAMILLES ne correspondent plus"
