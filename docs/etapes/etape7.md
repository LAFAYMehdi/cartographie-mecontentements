# Étape 7 — Clustering et expérience prédictive

## Objectif

Regrouper les 1 000 fiches de l'étape 6 en **familles de problèmes** interprétables, avec un choix de variables, d'algorithme et de nombre de groupes **appuyé sur des mesures**.

## Fichiers créés

| Fichier | Rôle |
|---|---|
| `src/features.py` | `VecteurFiche` : transforme une fiche en vecteur numérique (interface scikit-learn). |
| `scripts/05_train_clustering.py` | L'expérience, les figures et, avec `--k`, la sauvegarde du modèle. |
| `models/pipeline.joblib` | **Le modèle retenu** : encodage + K-Means, dans un seul `Pipeline`. |
| `data/fiches_groupes.parquet` | Les 1 000 fiches avec leur colonne `groupe`. |
| `results/etape7_comparaison.csv` | Toutes les mesures : 12 variantes × k de 2 à 12. |
| `results/etape7_choix_k.png` | Les courbes de ces mesures. |
| `results/etape7_acp.png` | Les 6 groupes projetés en 2D. |

Le plan prévoyait `04_train_clustering.py` ; le préfixe `04` étant pris par l'évaluation de l'extraction, le script s'appelle `05_…`.

## De la fiche au vecteur

Chaque famille d'aspects devient une colonne 0/1 (12 colonnes). Une fiche qui cite le prix et le SAV a un 1 dans ces deux colonnes. En option : le ton (4 colonnes 0/1), la gravité (1 colonne) et le secteur (25 colonnes 0/1).

Les listes de valeurs viennent du schéma (`src/schema.py`) et non des données, donc un nouvel avis a toujours le même nombre de colonnes.

## L'expérience

Trois choses varient, soit 12 variantes :

- **algorithme** : K-Means ou CAH (critère de Ward) ;
- **secteur** : sans ou avec ;
- **variables** : aspects seuls, ou aspects + ton + gravité (gravité ramenée sur 0-1, ou standardisée).

### Les mesures

- **Inertie** : somme des distances au carré entre chaque avis et le centre de son groupe. Elle baisse toujours quand k augmente ; on cherche un « coude ».
- **Silhouette** (de −1 à 1) : un avis est-il plus proche de son groupe que du groupe voisin ?
- **Stabilité (ARI)** : on apprend sur 80 % des avis, on range les 20 % restants, et on compare à un clustering refait sur ces 20 % seuls. 1 = mêmes groupes, 0 = hasard. Moyenne sur 10 découpages. La CAH n'ayant pas de `predict`, on range au centre le plus proche.
- **NMI avec le secteur ou le ton** (de 0 à 1) : à quel point le groupe se devine à partir du secteur ou du ton.

**Attention** : inertie et silhouette dépendent des colonnes utilisées. On compare sans réserve des k différents d'une même variante, mais pas directement des variantes qui n'ont pas les mêmes colonnes.

## Résultats

![Courbes](../../results/etape7_choix_k.png)

### 1. Avec le ton, on retrouve le ton

| Variables (K-Means, sans secteur, k = 4) | Silhouette | Stabilité | NMI ton |
|---|---|---|---|
| aspects + ton + gravité (0-1) | 0,20 | 0,92 | **1,00** |
| aspects + ton + gravité (standardisée) | 0,25 | 1,00 | **1,00** |
| aspects seuls | 0,17 | 0,30 | 0,01 |

C'est le résultat le plus instructif. Avec le ton, les 4 groupes sont **exactement les 4 tons**. La silhouette et la stabilité sont les meilleures, mais le clustering ne nous apprend rien : on avait déjà la colonne `ton`. **Une bonne silhouette ne suffit pas à rendre des groupes utiles.**

La raison : le ton occupe des colonnes où chaque avis a exactement un 1, ce qui crée des paquets très nets, alors que les aspects se combinent de nombreuses façons.

On regroupe donc sur les **aspects seuls**. Le ton et la gravité serviront à **décrire** les groupes (étape 8).

### 2. K-Means contre CAH (aspects seuls, sans secteur, k = 6)

| Algorithme | Silhouette | Stabilité | Plus petit groupe |
|---|---|---|---|
| **K-Means** | **0,18** | **0,46** | 120 |
| CAH (Ward) | 0,13 | 0,31 | 68 |

K-Means est meilleur sur les deux mesures calculées sur tous les avis, avec des groupes plus équilibrés. Il sait aussi ranger directement un nouvel avis, ce dont l'application a besoin.

### Sur des avis tenus à part

Le sujet demande une mesure sur des données qui n'ont pas servi à l'entraînement. Pour chacun des 10 découpages, on apprend sur 80 % des avis, on range les 20 % restants et on calcule la silhouette de ces 20 % (colonne `silhouette_tenue`).

| k = 6, aspects seuls, sans secteur | Silhouette, tous les avis | Silhouette, avis tenus à part |
|---|---|---|
| K-Means | 0,18 | 0,17 |
| CAH | 0,13 | 0,16 |

Pour K-Means les deux valeurs sont proches. Sur les avis tenus à part, la CAH est presque au même niveau en silhouette : l'avantage de K-Means vient surtout de la **stabilité** (0,46 contre 0,31) et du fait qu'il sait ranger un nouvel avis.

### 3. Sans ou avec le secteur (K-Means, aspects seuls, k = 6)

| Variante | Silhouette | Stabilité | NMI secteur |
|---|---|---|---|
| **sans secteur** | 0,18 | 0,46 | 0,39 |
| avec secteur | 0,14 | 0,47 | 0,49 |

La stabilité est la même. Avec le secteur, les groupes se rapprochent des secteurs, alors qu'on cherche des types de problèmes **communs à plusieurs secteurs**. On retient **sans secteur**.

Le NMI de 0,39 sans secteur montre que les aspects dépendent naturellement du secteur (une panne de réseau n'arrive pas au restaurant).

### 4. Choix de k

| k | 2 | 3 | 4 | 5 | **6** | 7 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|---|---|
| Silhouette | 0,14 | 0,15 | 0,17 | 0,17 | **0,18** | 0,19 | 0,19 | 0,21 | 0,22 |
| Stabilité | 0,32 | 0,23 | 0,30 | 0,37 | **0,46** | 0,42 | 0,40 | 0,39 | 0,42 |

Il n'y a **pas de coude net**, et la silhouette monte lentement avec k : les mesures ne désignent pas un k évident. On retient **k = 6** : c'est le maximum de stabilité, la silhouette gagne peu au-delà, et 6 groupes restent lisibles.

## Le modèle retenu

K-Means, k = 6, aspects seuls, sans secteur.

| Groupe | Avis | Aspects dominants |
|---|---|---|
| 0 | 191 | prix et facturation (97 %), service client (58 %) |
| 1 | 174 | qualité de la prestation (83 %), confort et équipement (48 %) |
| 2 | 200 | délais (88 %), communication (75 %) |
| 3 | 155 | fiabilité technique (99 %), communication (56 %), service client (55 %) |
| 4 | 160 | qualité du produit (99 %), démarches et contrat (34 %) |
| 5 | 120 | délais (100 %) et qualité de la prestation (100 %) |

La gravité moyenne est proche d'un groupe à l'autre (3,6 à 3,8) : un type de problème n'est pas plus grave qu'un autre dans ce jeu.

![ACP](../../results/etape7_acp.png)

L'ACP ne conserve que **30 % de la variance** (16 % + 14 %) : les groupes qui se chevauchent sur le dessin sont en partie séparés dans les autres dimensions. Un léger bruit est ajouté aux points, car beaucoup de fiches ont exactement le même vecteur.

## Limites

- **Groupes peu séparés** : silhouette de 0,18. Les avis combinent librement les aspects, il n'y a pas de frontières naturelles.
- **Stabilité moyenne** (ARI 0,46) : sur d'autres avis, les groupes changeraient en partie.
- **k discutable** : choisi sur la stabilité et la lisibilité, sans coude net.
- **Groupes 2 et 5 proches** : tous deux parlent de délais.
- **Erreurs d'extraction propagées** : une famille mal attribuée à l'étape 6 déplace l'avis.
- **Données synthétiques** : les aspects viennent de listes par secteur.

## Comment relancer

Depuis la racine du dépôt, avec l'environnement virtuel activé (aucune clé d'API nécessaire) :

```powershell
python scripts/05_train_clustering.py --k 6
```

Sans `--k`, le script refait la comparaison sans toucher au modèle. Si une autre version de scikit-learn refuse de charger `pipeline.joblib`, cette commande le régénère.

## À retenir pour l'oral

- **Question** : quelles variables, quel algorithme, combien de groupes ?
- **Le piège évité** : avec le ton, silhouette et stabilité sont excellentes, mais les groupes sont exactement les tons (NMI 1,00).
- **K-Means plutôt que la CAH** : plus stable, et il sait ranger un nouvel avis.
- **Sans secteur**, pour trouver des problèmes communs à plusieurs secteurs.
- **k = 6** : maximum de stabilité ; pas de coude net, il faut le dire.
- **Modèle entraîné hors de l'application** puis sauvegardé avec `joblib.dump`.
