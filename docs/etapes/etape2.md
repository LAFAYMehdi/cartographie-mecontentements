# Étape 2 — Données : exploration et échantillon

## 1. Objectif

Avant d'envoyer des avis au LLM (étape 3) puis de les regrouper (étape 7), il faut :

1. **comprendre les données** : ce qu'elles contiennent, leur forme, leurs pièges ;
2. **choisir les 1 000 avis** qui seront traités, de façon justifiable et reproductible ;
3. **lister les aspects critiqués** (« débit », « literie », « honoraires »…), pour définir ensuite les familles d'aspects du schéma Pydantic.

Cette étape n'appelle pas le LLM : c'est du traitement de données classique avec pandas.

## 2. Fichiers créés

| Fichier | Produit par | Rôle |
|---|---|---|
| `scripts/01_prepare_data.py` | écrit à la main | Télécharge le jeu, tire l'échantillon, liste les aspects. |
| `data/avis_clients.parquet` | le script | Copie du jeu complet (15 000 avis, 724 Ko). Committée pour travailler hors connexion. |
| `data/sample.parquet` | le script | Les 1 000 avis négatifs retenus : `id_source`, `text`, `rating`, `secteur_regex`. |
| `data/aspects_bruts.csv` | le script | Les 94 aspects bruts des avis négatifs, avec leur fréquence et leurs secteurs. |
| `data/correspondance_aspects.csv` | écrit à la main | Proposition : chaque aspect brut rattaché à une famille. **À valider en binôme.** |
| `notebooks/01_exploration.ipynb` | écrit puis exécuté | Exploration commentée, avec graphiques. |
| `results/etape2_*.png` | le notebook | Figures : notes, secteurs, longueur des avis, aspects. |

Les fichiers produits par le script sont committés : ils sont petits, et le script les régénère à l'identique.

## 3. Le jeu de données

- **Source** : [BenGaia/avis-clients](https://huggingface.co/datasets/BenGaia/avis-clients) sur Hugging Face, licence **CC BY 4.0** (réutilisation libre en citant la source).
- **Contenu réel** : 15 000 avis en français, deux colonnes, `text` (l'avis) et `rating` (note de 1 à 10). La fiche du jeu annonce des colonnes `input`/`output` : c'est faux.
- **Format** : le dépôt ne contient qu'un fichier JSONL (un objet JSON par ligne). Hugging Face en publie une conversion automatique en Parquet, sur la branche `refs/convert/parquet`. Le script télécharge ce Parquet, qui se lit directement avec `pd.read_parquet` et garde les types des colonnes.

### Découverte : les avis sont générés par un programme

Tous les avis suivent le même **gabarit** :

```
Très déçu pour ce service (hôtel). petit-déjeuner mal géré ; chambre mal géré. Multiples erreurs, aucun suivi...
└─ ouverture ─┘                └secteur┘ └──── 2 à 4 aspects + qualificatif ────┘ └─ phrases génériques ─┘
```

Les indices :

- exactement **1 500 avis par note**, ce qui n'arrive jamais avec de vrais avis ;
- dans les avis négatifs, seulement **5 qualificatifs** : « mal géré », « décevant », « problématique », « correct mais pas parfait », « correct mais peut s'améliorer » ; l'accord n'est même pas fait (« propreté mal géré ») ;
- chaque phrase d'ouverture correspond à une plage de notes fixe : « Catastrophique » n'apparaît que pour les notes 1–2, « Décevant » pour 3–4, « Globalement satisfaisant » pour 5.

## 4. Le script pas à pas

Lancement depuis la racine du dépôt : `python scripts/01_prepare_data.py`.

### 4.1 Télécharger le jeu (`charger_source`)

Si `data/avis_clients.parquet` existe déjà, le script le lit directement. Sinon, il le télécharge avec `hf_hub_download(...)` et le copie dans `data/`.

Le téléchargement utilise une **révision figée** (`REVISION = "c9da90..."`), c'est-à-dire l'identifiant exact d'un commit du dépôt Hugging Face. Si l'auteur modifie son jeu plus tard, on téléchargera toujours la même version.

### 4.2 Lire le secteur avec une regex

```python
SECTEUR_RE = r"pour ce service \(([^)]+)\)"
df["secteur_regex"] = df["text"].str.extract(SECTEUR_RE)[0].fillna("")
```

- `\(` et `\)` : les parenthèses du texte. Elles sont échappées, car `(` ouvre un groupe en regex.
- `([^)]+)` : le groupe capturé, soit un ou plusieurs caractères qui ne sont pas `)`.
- `str.extract` renvoie le groupe capturé, ou `NaN` si l'avis n'a pas de parenthèses. `fillna("")` remplace `NaN` par une chaîne vide.

**Pourquoi seulement pour stratifier et explorer ?** À l'étape 3, c'est le LLM qui doit trouver le secteur, en particulier dans les 20 % d'avis sans parenthèses. La colonne `secteur_regex` n'est donc pas une vérité terrain. Elle servira aussi de **base de comparaison** à l'étape 5 : le LLM fait-il mieux qu'une simple regex ?

### 4.3 Extraire les aspects (`extraire_aspects`)

Pour l'avis `« Très déçu pour ce service (hôtel). chambre mal géré ; literie décevant. Plus jamais. »` :

1. `texte.split(". ", 2)` coupe aux points, au plus 2 fois : `["Très déçu pour ce service (hôtel)", "chambre mal géré ; literie décevant", "Plus jamais."]` ;
2. on prend le 2ᵉ morceau et on le coupe aux `" ; "` : `["chambre mal géré", "literie décevant"]` ;
3. une regex retire le qualificatif en fin de chaîne (`$`) : `["chambre", "literie"]`.

### 4.4 Garder les avis négatifs

```python
negatifs = df[df["rating"] <= 5].reset_index(names="id_source")
```

Le projet porte sur les mécontentements, donc on garde les notes de 1 à 5 : **7 500 avis**. `reset_index(names="id_source")` conserve la position d'origine de chaque avis, pour pouvoir le retrouver dans le jeu complet.

### 4.5 Tirer un échantillon stratifié

**Pourquoi 1 000 avis ?** Chaque avis coûte un appel au LLM. Les API gratuites limitent le nombre de requêtes (environ 1 000 par jour chez Groq), et 1 000 avis suffisent pour un clustering.

**Pourquoi « stratifié » ?** Un tirage au hasard simple peut, par malchance, sous-représenter un secteur ou une note. Le **tirage stratifié** découpe la population en groupes (les strates) et tire dans chacun en respectant sa proportion. Ici, une strate est un couple **secteur × note**, par exemple `hôtel|3`. Les avis sans parenthèses forment leur propre secteur, `(sans secteur)` : ce sont les cas où le LLM doit vraiment deviner le secteur, on veut donc les garder dans les bonnes proportions.

```python
strate = secteur + "|" + note          # ex. "hôtel|3"
echantillon, _ = train_test_split(
    negatifs, train_size=1000, stratify=strate, random_state=42
)
```

- `train_test_split` sert d'habitude à séparer entraînement et test. Ici, on l'utilise pour son option `stratify` : on garde la partie « train » (1 000 avis) et on jette le reste (`_`).
- `random_state=42` fixe la **graine du hasard** : relancer le script donne exactement les mêmes 1 000 avis. Les deux membres du binôme et le correcteur travaillent donc sur les mêmes données. La valeur 42 est une convention, n'importe quel entier fixe convient.

### 4.6 Compter les aspects

```python
negatifs.explode("aspects_bruts").groupby("aspects_bruts").agg(...)
```

`explode` crée une ligne par aspect : un avis à 3 aspects devient 3 lignes. `groupby` compte ensuite les occurrences de chaque aspect et liste les secteurs où il apparaît. Le résultat va dans `data/aspects_bruts.csv`.

### 4.7 Contrôles

Le script vérifie ses hypothèses avec `assert` et s'arrête avec une erreur si l'une est fausse :

- les colonnes `text` et `rating` existent ;
- chaque avis négatif a entre 2 et 4 aspects : sinon, le découpage du gabarit a échoué ;
- l'échantillon contient exactement 1 000 avis.

Mieux vaut un script qui plante qu'un script qui produit des données fausses sans prévenir.

## 5. Résultats de l'exploration

Chiffres issus de `notebooks/01_exploration.ipynb` :

| Mesure | Valeur |
|---|---|
| Avis au total | 15 000 (1 500 par note, de 1 à 10) |
| Avis négatifs (note ≤ 5) | 7 500 |
| Secteurs | 25, de 434 avis (restaurant) à 519 (électroménager) |
| Avis avec secteur entre parenthèses | 80,0 %, entre 19 et 21 % sans secteur quelle que soit la note |
| Longueur des avis | 33 mots en moyenne, de 8 à 73 |
| Aspects par avis négatif | 2, 3 ou 4, à parts presque égales |
| Aspects bruts distincts (avis négatifs) | 94 |
| Échantillon | 1 000 avis, environ 200 par note, 204 sans secteur |
| Écart de proportion par secteur, échantillon contre population | 0,1 point au maximum |

Autres constats :

- Une dizaine d'aspects seulement sont partagés entre secteurs : « délais » (6 secteurs, 1 213 occurrences), « accueil », « support », « prix »… Les autres n'appartiennent qu'à un secteur : « literie » vient forcément de l'hôtellerie. **Même sans parenthèses, les aspects révèlent presque toujours le secteur.**
- La phrase d'ouverture suffit à déduire la plage de notes (1–2, 3–4 ou 5).

Ces deux constats ont une conséquence pour l'étape 5 : une approche par regex sera une base de comparaison très forte face au LLM.

## 6. Correspondance aspects → familles (à valider)

94 aspects, c'est trop pour un clustering : chacun deviendrait une colonne presque toujours à 0, et deux avis d'hôtel et de restaurant critiquant la même chose (« la propreté », « l'hygiène ») ne se ressembleraient pas. On ramène donc les aspects à **11 familles communes à tous les secteurs**, dans `data/correspondance_aspects.csv` :

| Famille | Aspects | Occurrences | Exemples |
|---|---|---|---|
| `qualite_produit` | 26 | 5 590 | plats, fraîcheur, pédagogie, coupe |
| `confort_equipement` | 13 | 2 543 | literie, bruit, ergonomie, interface |
| `delai_attente` | 8 | 2 538 | délais, ponctualité, file d'attente |
| `prix_facturation` | 9 | 2 386 | prix, honoraires, frais, facture |
| `fiabilite_technique` | 12 | 2 146 | réseau, débit, stabilité |
| `service_client` | 5 | 2 057 | SAV, support, assistance |
| `personnel_accueil` | 6 | 1 951 | accueil, conseiller, écoute |
| `demarches_contrat` | 7 | 1 602 | contrat, dossier, réservation |
| `communication_information` | 5 | 1 049 | signalétique, mode d'emploi, suivi |
| `securite` | 1 | 396 | sécurité |
| `proprete_hygiene` | 2 | 275 | propreté, hygiène |

Les colonnes du fichier : `aspect_brut`, `famille_proposee`, `ambigu` (`oui` si discutable), `remarque` (l'autre famille possible).

**Points à trancher en binôme avant l'étape 3 :**

- **15 aspects ambigus.** Exemple : « service » désigne le service en salle au restaurant (`personnel_accueil`), mais le service client en assurance (`service_client`). Autres cas : « encaissement », « horaires », « vol », « virement », « rayons »…
- **`qualite_produit` est trop large** : 26 aspects et 37 % des occurrences. C'est justement l'erreur déjà observée avec le LLM, qui met `qualite_produit` partout. On peut envisager de la scinder (ex. produit / prestation).
- **`demarches_contrat`** n'était pas prévue dans `PLAN.md` : à garder ou à fusionner.
- **`securite`** ne contient qu'un aspect, et **`proprete_hygiene`** deux.

Une fois validé, ce fichier servira aussi de référence pour l'annotation manuelle (étape 4).

## 7. Limites

- **Avis synthétiques** construits sur gabarits : vocabulaire pauvre (94 aspects, 5 qualificatifs), notes parfaitement équilibrées. Le jeu permet de démontrer la méthode, mais pas de mesurer la robustesse du LLM sur de vrais avis. Les scores obtenus seront plus élevés que sur des données réelles.
- **Secteur facile à deviner** : écrit dans 80 % des avis, et trahi par les aspects dans le reste.
- **Fiche du jeu inexacte** : colonnes `input`/`output` annoncées au lieu de `text`/`rating`, et caractère synthétique non mentionné.
- **Filtre `rating <= 5` imparfait** : la note 5 contient des avis mitigés, voire plutôt positifs (« Assez bien », « Globalement satisfaisant »).
- **Correspondance aspects → familles subjective** : faite à la main, avec des cas ambigus.

## 8. Comment relancer

Depuis la racine du dépôt, dans l'environnement Python du projet :

```powershell
pip install -r requirements.txt
python scripts/01_prepare_data.py
```

Sortie attendue :

```
15000 avis, 7500 négatifs (note <= 5), échantillon : 1000
Secteur entre parenthèses : 80.0% des avis
94 aspects bruts distincts dans les avis négatifs
Notes dans l'échantillon : {1: 201, 2: 200, 3: 200, 4: 199, 5: 200}
```

Pour le notebook, il faut en plus Jupyter (`pip install jupyter`), puis ouvrir `notebooks/01_exploration.ipynb` et tout exécuter. Le notebook réutilise les fonctions du script, pour que les deux donnent exactement les mêmes résultats.

## 9. À retenir pour l'oral

- **Pourquoi stratifier ?** Pour que l'échantillon garde les proportions de secteurs et de notes, y compris les avis sans secteur, les plus intéressants pour le LLM.
- **Pourquoi `random_state` ?** Pour la reproductibilité : même script, mêmes 1 000 avis.
- **Pourquoi la regex sert seulement à stratifier ?** Trouver le secteur est le travail du LLM. La regex sert d'outil de préparation et de base de comparaison.
- **Pourquoi des familles d'aspects ?** Pour passer de 94 aspects propres à chaque secteur à une dizaine de catégories communes. Sans cela, le clustering ne trouverait pas de groupes qui traversent les secteurs.
- **La limite principale** : des avis synthétiques sur gabarits.
