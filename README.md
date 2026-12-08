# Cartographie des mécontentements

Projet IA BUT3 — **Sujet 1 : clustering × sorties structurées**, application **Gradio**.

Un LLM transforme un avis client en fiche structurée (secteur, aspects critiqués, ton, gravité). Un clustering regroupe ces fiches en **6 familles de problèmes**, et l'application montre le portrait de chaque famille.

## Outils

Python, Pydantic (schéma de la fiche), API Mistral via le SDK `openai`, scikit-learn (K-Means, CAH, ACP), pandas, matplotlib, Gradio.

## Installation et lancement

Prérequis : Git et Python (testé avec Python 3.13, sous Windows).

```powershell
git clone https://github.com/LAFAYMehdi/cartographie-mecontentements.git
```

```powershell
cd cartographie-mecontentements
```

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

(Sous macOS ou Linux : `source .venv/bin/activate`.)

```powershell
pip install -r requirements.txt
```

```powershell
python app.py
```

Puis ouvrir http://127.0.0.1:7860.

### Clé d'API

Sans clé, l'application démarre et analyse les avis du jeu (bouton « Avis du jeu au hasard »), dont les fiches sont pré-calculées. Pour analyser **un texte nouveau**, copier `.env.example` en `.env` et remplir la clé :

```bash
LLM_BASE_URL=https://api.mistral.ai/v1
LLM_API_KEY=votre-clé
LLM_MODEL=mistral-small-latest
```

`.env` est exclu par le `.gitignore` et ne doit jamais être committé. `python scripts/00_test_llm.py` vérifie que la clé fonctionne.

## Ce que fait l'application

```
avis (texte libre) ──LLM──> fiche structurée ──K-Means──> groupe ──> portrait
```

| Onglet | Contenu |
|---|---|
| **Analyser un avis** | La fiche de l'avis, le groupe prédit et son portrait, l'avis placé sur la carte, et un message quand le modèle hésite entre deux groupes. |
| **Cartographie** | Tableau groupes × aspects, répartition par secteur, nuage ACP des 1 000 avis. |
| **Version ratée contre la nôtre** | Zero-shot contre few-shot sur un même avis, et le clustering avec le ton contre le nôtre (sans connexion). |
| **Expériences** | Les résultats des deux expériences. |

### Le rôle de chaque notion

- **Sorties structurées** : le LLM remplit un schéma Pydantic (`src/schema.py`) avec des valeurs autorisées. Sans lui, on ne peut pas transformer un texte nouveau en données comparables.
- **Clustering** : K-Means regroupe les fiches sans qu'on ait défini les catégories à l'avance. Sans lui, on aurait 1 000 fiches isolées, sans familles de problèmes.

Le modèle de clustering est entraîné hors de l'application, sauvegardé avec `joblib` et chargé au démarrage.

## Données

[BenGaia/avis-clients](https://huggingface.co/datasets/BenGaia/avis-clients), Hugging Face, licence **CC BY 4.0** : 15 000 avis, notés de 1 à 10, 25 secteurs.

On garde les avis négatifs (note ≤ 5, soit 7 500) et on tire un **échantillon de 1 000 avis**, stratifié secteur × note, `random_state = 42`. Le détail est dans [etape2.md](docs/etapes/etape2.md).

**Les avis sont synthétiques** : ils suivent des gabarits (une ouverture, 2 à 4 aspects avec un qualificatif, des phrases générales), ce que la fiche du jeu ne dit pas. Environ 80 % écrivent le secteur entre parenthèses.

## Expérience 1 : extraction par le LLM

**Question** : zero-shot ou few-shot (5 exemples) ? Et le LLM fait-il mieux qu'une simple regex pour le secteur ?

Modèle `mistral-small-latest`, température 0, comparé à 50 fiches de référence.

| Mesure | zero-shot | few-shot | regex |
|---|---|---|---|
| Secteur (exactitude) | 0,98 | 0,98 | 0,80 |
| Secteur, 10 avis sans parenthèses | 0,90 | 0,90 | 0,00 |
| Ton (exactitude) | 0,64 | **0,72** | — |
| Gravité exacte | 0,62 | **0,70** | — |
| Gravité à ±1 | 0,92 | **1,00** | — |
| Familles d'aspects (Jaccard) | 0,55 | **0,73** | — |
| Mots de l'avis (Jaccard) | 0,56 | **0,97** | — |

![Comparaison](results/etape5_comparaison.png)

**Interprétation.** Le few-shot est retenu. L'écart solide porte sur les aspects : en zero-shot, le LLM prend les phrases générales (« manque de suivi ») pour des aspects dans 32 avis sur 50, contre 4 en few-shot. Les écarts sur le ton et la gravité sont des tendances : sur 50 avis, un avis vaut 2 points. La regex échoue dès que le secteur n'est pas écrit.

**La référence.** L'annotation du membre A (50 avis) a été pré-remplie par règles à partir du [guide](docs/guide_annotation.md). Le membre B a annoté à la main 15 de ces avis, et les 37 désaccords ont été tranchés. Accord entre A et B : secteur κ = 0,71, ton κ = 0,73, gravité κ = 0,53, familles d'aspects Jaccard 0,41.

Détails : [etape4.md](docs/etapes/etape4.md), [etape5.md](docs/etapes/etape5.md). Les 1 000 avis ont ensuite été extraits en few-shot, sans aucun échec ([etape6.md](docs/etapes/etape6.md)).

## Expérience 2 : clustering

**Question** : quelles variables, quel algorithme, combien de groupes ? On compare K-Means et CAH, avec et sans le secteur, avec les aspects seuls ou avec ton et gravité, pour k de 2 à 12.

Mesures : coude (inertie), silhouette (sur tous les avis, et sur 20 % **tenus à part** de l'apprentissage), **stabilité** (ARI entre les groupes appris sur 80 % des avis et un clustering refait sur les 20 % restants), lien avec le secteur et le ton (NMI).

![Courbes](results/etape7_choix_k.png)

| Constat | Mesure | Décision |
|---|---|---|
| Avec le ton, les 4 groupes sont exactement les 4 tons | NMI ton = 1,00 | Aspects seuls |
| K-Means est plus stable que la CAH (k = 6) | ARI 0,46 contre 0,31 ; silhouette sur avis tenus à part 0,17 contre 0,16 | K-Means |
| Le secteur rapproche les groupes des secteurs | NMI secteur 0,49 contre 0,39 | Sans secteur |
| Pas de coude net, stabilité maximale à 6 | ARI 0,46 | k = 6 |

Sur des avis qui n'ont pas servi à l'apprentissage, la silhouette du modèle retenu est de **0,17** (0,18 sur tous les avis) : les groupes ne tiennent pas seulement aux avis d'entraînement, mais ils restent peu séparés.

**Interprétation.** Une bonne silhouette ne suffit pas : avec le ton, les scores sont meilleurs mais les groupes n'apprennent rien. Détails : [etape7.md](docs/etapes/etape7.md).

### Les 6 groupes

| Groupe | Avis |
|---|---|
| Attente sans information | 200 |
| Prix et facturation | 191 |
| Prestation et confort décevants | 174 |
| Produit de mauvaise qualité | 160 |
| Pannes techniques | 155 |
| Prestation tardive et mal faite | 120 |

## Limites

- **Avis synthétiques** : les résultats seraient sans doute moins bons sur de vrais avis.
- **Jeu de référence petit** (50 avis, 15 en double) et en partie pré-rempli par règles : il ne remplace pas une annotation entièrement manuelle.
- **Groupes peu séparés** (silhouette 0,18) et moyennement stables (ARI 0,46) ; le choix de k reste discutable.
- **Erreurs du LLM propagées** : une famille mal attribuée déplace l'avis dans un autre groupe.
- **Dépendance à une API** : coût, quota, et un modèle que le fournisseur peut modifier. À température 0, 5 fiches sur 50 ont changé entre deux exécutions.
- **Filtre d'entrée partiel** : le schéma oblige le LLM à citer un aspect, et devant « bonjour » il en inventait. L'application écarte les fiches dont aucun mot ne figure dans le texte, mais du charabia recopié tel quel passe encore, et un avis positif reçoit un groupe (avec un avertissement si la gravité vaut 1).

## Reproduire les résultats

Les fiches et les réponses du LLM sont committées : les étapes 5, 7 et 8 se relancent **sans clé d'API**.

```powershell
python scripts/01_prepare_data.py
```

```powershell
python scripts/04_eval_extraction.py
```

```powershell
python scripts/05_train_clustering.py --k 6
```

```powershell
python scripts/06_portraits.py
```

## Vérifications

Les scripts s'arrêtent d'eux-mêmes si les données et le modèle ne correspondent plus (`assert`). Il n'y a pas de suite de tests automatisés.

## Organisation du dépôt

```
app.py            application Gradio
src/              configuration, schéma, appel au LLM, vecteurs
scripts/          données, extraction, évaluation, clustering, portraits
data/             échantillon, annotations, fiches
models/           modèle entraîné et portraits
results/          tableaux et figures
docs/etapes/      une page d'explication par étape
```

## Contexte

Projet du module IA de BUT3 informatique, réalisé en binôme par Mehdi Lafay et Eloi Dupasquier. Énoncé : [davidlaiymani/IA_BUT3](https://github.com/davidlaiymani/IA_BUT3).
