# Étape 6 — Extraction en lot

## Objectif

Transformer les **1 000 avis** de l'échantillon (`data/sample.parquet`) en **1 000 fiches structurées**, que le clustering de l'étape 7 utilisera.

On applique la configuration choisie à l'étape 5 : **few-shot** (5 exemples annotés dans le prompt), **température 0**, sortie structurée **`json_schema`**. Modèle : `mistral-small-latest`.

## Fichiers créés ou modifiés

| Fichier | Rôle |
|---|---|
| `scripts/02_extract.py` | L'extraction en lot : reprise, échecs, progression, puis écriture du Parquet. |
| `scripts/02b_controle_fiches.py` | Le contrôle qualité : chiffres, distributions, cohérence avec la note, comparaison avec l'étape 5, tirage de 10 fiches à relire. N'appelle pas le LLM. |
| `src/llm.py` | Reçoit `appeler_llm` (pause, erreurs 429, chronométrage) et ses constantes, **déplacées** depuis `scripts/04_eval_extraction.py` pour être partagées. Ajout de l'exception `QuotaDepasse`. |
| `scripts/04_eval_extraction.py` | Importe maintenant `appeler_llm` depuis `src/llm.py`. Ses résultats sont inchangés (vérifié en le relançant depuis le cache). |
| `data/fiches.jsonl` | Le journal brut : une ligne JSON par avis traité (fiche, durée, tentatives, jetons). Sert de cache pour la reprise. |
| `data/fiches.parquet` | **Le résultat** : 1 000 lignes, colonnes `id_source`, `text`, `rating`, `secteur`, `aspects`, `aspects_bruts`, `ton`, `gravite`. |
| `results/etape6_distributions.png` | Distribution des secteurs, familles, tons et gravités. |
| `results/etape6_gravite_par_note.png` | Part de chaque gravité selon la note de l'avis. |
| `results/etape6_ecarts_etape5.csv` | Les écarts entre les fiches de l'étape 6 et celles de l'étape 5 sur les 50 avis annotés. |
| `results/etape6_relecture.csv` | Les 10 fiches tirées au hasard pour la relecture. |
| `results/etape6_controle.txt` | La sortie complète du script de contrôle. |

`data/fiches_echecs.jsonl` n'existe pas : il n'y a eu **aucun échec**. Le script le crée au premier échec.

Pourquoi `02_extract.py` alors que l'évaluation s'appelle `04_…` ? Le nom `02_extract.py` vient de `PLAN.md`. Le contrôle s'appelle `02b_…` pour rester à côté de lui.

## Fonctionnement pas à pas

### 1. Réutiliser le code de l'étape 5 au lieu de le réécrire

À l'étape 5, `scripts/04_eval_extraction.py` contenait déjà la fonction `appeler_llm`. Elle appelle `extraire_fiche`, chronomètre l'appel et gère les erreurs 429. Un script dont le nom commence par un chiffre ne peut pas être importé (`import 04_eval_extraction` est une erreur de syntaxe). On a donc **déplacé** `appeler_llm` dans `src/llm.py`, et les deux scripts l'importent.

Une seule modification : quand le quota reste dépassé, `appeler_llm` lève maintenant `QuotaDepasse` au lieu d'une `RuntimeError`. Une fiche invalide lève déjà une `RuntimeError`. Avec deux types d'exception différents, le script d'extraction distingue « le modèle a échoué » de « le fournisseur nous fait attendre ».

### 2. Écriture immédiate dans un fichier jsonl

Après chaque avis, le script **ajoute une ligne** au fichier (`ajouter_ligne`, ouverture en mode `"a"`). Le format JSON Lines (un objet JSON par ligne) convient bien :
- ajouter une ligne ne réécrit pas le reste du fichier ;
- si le programme est tué au milieu, on perd au pire l'avis en cours.

```json
{"id_source": 3, "modele": "mistral-small-latest", "mode": "few_shot",
 "fiche": {"secteur": "télécom", "aspects": ["fiabilite_technique", "prix_facturation", "service_client"],
           "aspects_bruts": ["réseau", "débit", "facture", "sav"], "ton": "decu", "gravite": 4},
 "erreur": null, "duree_s": 0.84, "tentatives": 1, "jetons_entree": 2143, "jetons_sortie": 71}
```

### 3. Reprise

Au démarrage, le script lit les `id_source` déjà présents dans `fiches.jsonl` et `fiches_echecs.jsonl`, puis il ne traite que les autres :

```python
deja_faits = {ligne["id_source"] for ligne in lire_jsonl(FICHES_JSONL) + lire_jsonl(ECHECS_JSONL)}
a_faire = echantillon[~echantillon["id_source"].isin(deja_faits)]
```

Cela a servi pour de vrai : le premier lancement a été arrêté au 622ᵉ avis. La relance a affiché « 622 avis déjà traités, 378 à extraire » et a continué sans refaire ni payer les 622 premiers.

Les échecs sont aussi sautés : sinon, un avis qui fait toujours échouer le modèle serait retenté, et payé, à chaque relance. Pour les retenter quand même, supprimer `data/fiches_echecs.jsonl`.

### 4. Les trois issues d'un appel (`extraire_une`)

| Situation | Ce qui se passe | Où ça va |
|---|---|---|
| Fiche valide | — | `fiches.jsonl` |
| Fiche invalide 3 fois de suite (validation Pydantic) | `extraire_fiche` renvoie l'erreur au LLM et redemande, puis abandonne | `fiches_echecs.jsonl` |
| Erreur réseau ou serveur (`APIError`) | le SDK `openai` réessaie déjà 5 fois ; si ça échoue encore, on l'enregistre | `fiches_echecs.jsonl` |
| Quota dépassé (erreur 429) | le SDK réessaie, puis `appeler_llm` attend 30 s (3 fois), puis `extraire_une` attend 5 min et recommence | rien : ce n'est pas un échec |

L'idée : **un avis raté ne doit jamais arrêter les 999 autres**, et une limite de débit n'est pas une erreur du modèle.

### 5. Pause entre les appels

`PAUSE_ENTRE_APPELS_S` (dans `src/llm.py`) valait **1,5 s** à l'étape 5, par prudence avec l'offre gratuite de Mistral. Pendant l'extraction, à la demande de l'utilisateur, elle est passée à **0 s**, puisque notre offre Mistral est payante. Les 622 premiers avis ont été faits avec une pause de 1,5 s, les 378 derniers sans pause. Aucune erreur 429 dans aucun des deux cas.

### 6. Progression et temps restant

Après chaque avis, une ligne :

```
[337/1000] id 4605 | écoulé 13 min 12 s | reste environ 25 min 58 s
```

Temps restant = (temps écoulé / avis faits) × avis restants. La moyenne inclut les pauses et les attentes : elle donne le rythme réel. Les `print(..., flush=True)` écrivent la ligne tout de suite, même quand la sortie est redirigée vers un fichier de log.

### 7. Écriture du Parquet (`ecrire_parquet`)

- `pd.json_normalize` met chaque champ de la fiche dans sa propre colonne.
- `drop_duplicates("id_source", keep="last")` garde une seule fiche par avis (voir l'incident plus bas).
- La jointure avec l'échantillon (`merge`) ajoute `text` et `rating`.
- Les listes (`aspects`, `aspects_bruts`) **restent des listes** : Parquet sait les stocker, alors qu'un CSV les aurait transformées en texte.

## Chiffres de l'extraction

| Mesure | Valeur |
|---|---|
| Fiches valides | **1 000 / 1 000** |
| Échecs | **0** |
| Avis ayant demandé plus d'une tentative | 0 (100 % de JSON valides du premier coup) |
| Erreurs 429 | 0 |
| Temps d'appel cumulé (sans les pauses) | 13,9 min, soit 0,84 s par avis |
| Durée réelle | environ 29,5 min : 24 min 17 s pour 622 avis avec 1,5 s de pause, puis 5 min pour 366 avis sans pause, sans compter l'interruption |
| Jetons d'entrée | 2 145 306, soit 2 145 par avis |
| Jetons de sortie | 70 442, soit 70 par avis |

Les chiffres collent à l'étape 5 (0,85 s et 2 143 jetons par avis). Les jetons d'entrée sont **30 fois plus nombreux** que ceux de sortie : ils viennent surtout du prompt système et des 5 exemples du few-shot, renvoyés à chaque avis. C'est le prix du few-shot.

**Incident.** Après l'interruption, deux relances ont tourné en même temps pendant quelques secondes : la nôtre, et celle d'une autre session qui passait la pause à 0. Les 7 mêmes avis ont donc été extraits deux fois : `fiches.jsonl` contient 1 007 lignes pour 1 000 avis. Ce n'est pas grave, pour deux raisons :
- `ecrire_parquet` ne garde qu'une ligne par avis ;
- le contrôle qualité dédoublonne avant de faire les totaux.

Leçon : la reprise protège contre un arrêt, **pas** contre deux processus qui écrivent dans le même fichier.

## Contrôle qualité

Lancement : `python scripts/02b_controle_fiches.py`. La sortie complète est dans `results/etape6_controle.txt`.

### Distributions (`results/etape6_distributions.png`)

- **Secteurs** : les 25 secteurs sont présents, de 31 (e-commerce) à 53 (logiciel/SaaS). La répartition est équilibrée, comme dans le jeu de départ.
- **Familles d'aspects** : toutes les familles servent. En tête : `communication_information` (394), `delai_disponibilite` (369), `qualite_prestation` (323), `service_client` (319). Rares : `securite` (51) et `proprete_hygiene` (39). On ne voit plus le travers « `qualite_produit` partout » du prompt minimal : 213 seulement.
- **Tons** : `en_colere` 354, `decu` 256, `mitige` 200, `agace` 190.
- **Gravités** : 5 → 350, 3 → 261, 2 → 201, 4 → 188, et **jamais 1**.

### Cohérence avec la note de l'avis (`results/etape6_gravite_par_note.png`)

| Note | Gravité moyenne |
|---|---|
| 1 ★ | 4,86 |
| 2 ★ | 4,88 |
| 3 ★ | 3,38 |
| 4 ★ | 3,31 |
| 5 ★ | 2,00 |

Corrélation de Spearman note / gravité : **−0,90**. Plus la note est basse, plus la gravité est haute : c'est le sens attendu. Le LLM ne voit **pas** la note, seulement le texte. Cette cohérence est donc une vraie vérification indépendante.

Deux remarques :
- les notes 1 et 2 se ressemblent, comme les notes 3 et 4 : leurs textes (gabarits synthétiques) se ressemblent aussi ;
- les 200 avis notés 5 ont **tous** la gravité 2. Dans ce jeu synthétique, un avis 5 ★ reste un avis mitigé avec des critiques (« assez bien mais… »). C'est cohérent avec notre échelle, où 2 veut dire « expérience mitigée ».

### Secteur : LLM contre regex

Sur les 796 avis qui écrivent leur secteur entre parenthèses, le LLM donne **le même secteur que la regex dans 100 % des cas**. Pour les 204 autres, il le déduit des aspects, et la relecture ci-dessous montre que ces déductions sont justes.

### Les 50 avis annotés : mêmes fiches qu'à l'étape 5 ?

À température 0, on attendait 50 fiches identiques. Résultat : **45 sur 50**. Les écarts concernent 5 avis (`results/etape6_ecarts_etape5.csv`) :

| Avis | Champ | Étape 5 | Étape 6 | Référence humaine |
|---|---|---|---|---|
| 2910 | ton, gravité | en_colere, 5 | decu, 4 | agace, 4 |
| 3600 | familles | …, personnel_accueil | …, communication_information | …, personnel_accueil |
| 4455 | ton, gravité | en_colere, 5 | decu, 4 | en_colere, 4 |
| 9572 | familles | + qualite_prestation | sans | sans |
| 12106 | gravité | 3 | 4 | 4 |

**Pourquoi ?** La température 0 rend le modèle *presque* déterministe, pas complètement. Chez le fournisseur, les calculs en virgule flottante sur GPU, faits par lots avec les requêtes d'autres clients, peuvent changer d'un cheveu les probabilités. Quand deux réponses sont presque à égalité, le choix peut basculer. Les écarts tombent justement sur des cas limites : 4 ou 5 de gravité, `decu` ou `en_colere`.

**Est-ce grave ?** Non. Par rapport à la référence humaine, l'étape 6 corrige 4 erreurs de l'étape 5 (gravité de 2910, 4455 et 12106, familles de 9572) et en ajoute 2 (ton de 4455, familles de 3600). Les métriques de l'étape 5 restent donc représentatives. Il faut seulement savoir qu'**une extraction relancée ne redonne pas exactement les mêmes fiches**. C'est pour cela que `data/fiches.parquet` est commité : l'étape 7 travaille sur un fichier figé.

### Relecture de 10 fiches tirées au hasard

Tirage : `fiches.sample(10, random_state=0)`, dans `results/etape6_relecture.csv`.

| Avis | Note | Secteur | Familles | Ton / gravité | Remarque |
|---|---|---|---|---|---|
| 14934 | 4 | télécom | fiabilite_technique, prix_facturation, communication_information, service_client | agace / 4 | Correct. « communication » et « délais » sont pris dans les phrases générales, et « délais » n'a pas sa famille `delai_disponibilite` : le plafond de 4 familles est atteint. |
| 12679 | 4 | électroménager *(déduit)* | confort_equipement, communication_information, qualite_produit | agace / 3 | Juste : secteur bien déduit de « bruit, mode d'emploi, consommation ». |
| 4112 | 3 | service public | delai_disponibilite, personnel_accueil, demarches_contrat, communication_information | decu / 3 | Juste. |
| 8069 | 3 | restaurant | qualite_produit, communication_information, confort_equipement | agace / 3 | **Erreur** : « carte des vins » rangée en `communication_information`. C'est l'offre du restaurant, donc plutôt `qualite_produit`. |
| 9866 | 4 | e-commerce | delai_disponibilite, qualite_produit, prix_facturation, service_client | decu / 4 | Juste (« service » en e-commerce → `service_client`, défendable). |
| 14580 | 2 | banque *(déduit)* | prix_facturation, service_client, demarches_contrat, personnel_accueil | en_colere / 5 | Juste : « Franchement nul… Plus jamais » donne bien 5. |
| 380 | 4 | location de voiture | demarches_contrat, qualite_produit, personnel_accueil, prix_facturation | decu / 4 | **Erreur** : « état du véhicule » rangé en `qualite_produit`. Notre définition met le véhicule loué dans `confort_equipement`. |
| 3113 | 2 | réparation *(déduit)* | demarches_contrat, prix_facturation, qualite_prestation | decu / 4 | Juste. |
| 4227 | 2 | retail | personnel_accueil, prix_facturation, delai_disponibilite, service_client | en_colere / 5 | Acceptable : « encaissement » → prix est discutable, et `service_client` vient de la phrase « aucun suivi… malgré plusieurs relances ». |
| 10456 | 4 | transport | communication_information, delai_disponibilite, confort_equipement, qualite_prestation | decu / 3 | Acceptable : « bagages » → `qualite_prestation` se défend. |

Bilan :
- **secteurs** : 10 sur 10 justes, dont 3 déduits sans parenthèses ;
- **tons et gravités** : tous plausibles ;
- **familles** : 2 erreurs nettes sur 10 fiches. Les deux sont des aspects frontières (une carte des vins, un véhicule loué), ce que mesurait déjà le Jaccard de 0,73 de l'étape 5.

## Limites

- **Pas de reproductibilité parfaite** : 5 fiches sur 50 changent d'une exécution à l'autre, malgré la température 0. Le fichier commité fait foi.
- **Erreurs de familles** sur les aspects frontières (environ 2 sur 10 dans la relecture). Elles se propagent au clustering : une fiche mal rangée tire son groupe un peu à côté.
- **Plafond de 4 familles** : un avis qui cite 5 aspects différents en perd un (avis 14934).
- **Données synthétiques** : la gravité suit presque exactement la note (Spearman −0,90, et toutes les 5 ★ en gravité 2). Les textes viennent de quelques gabarits. Sur de vrais avis, ce serait plus varié et plus difficile. Pour l'étape 7, la gravité apporte donc peu d'information en plus de la note.
- **Gravité 1 jamais utilisée** : aucun avis du jeu n'est « globalement satisfait ». La classe reste vide.
- **La reprise ne protège pas d'un double lancement** : deux processus en même temps écrivent deux fois les mêmes avis. Le dédoublonnage du Parquet limite le dégât, mais les appels sont payés deux fois.

## Comment relancer

Depuis la racine du dépôt, avec un fichier `.env` rempli (`LLM_API_KEY`) :

```powershell
python scripts/02_extract.py
```

- Tel quel, il ne fait rien de neuf : les 1 000 avis sont déjà dans `data/fiches.jsonl`. Il réécrit seulement `data/fiches.parquet`.
- Pour tout refaire : supprimer `data/fiches.jsonl`. Comptez environ 15 minutes sans pause, et des fiches légèrement différentes (voir plus haut).
- Pour retenter les échecs : supprimer `data/fiches_echecs.jsonl`.
- Pour aller moins vite (offre gratuite) : remettre `PAUSE_ENTRE_APPELS_S = 1.5` dans `src/llm.py`.

Puis le contrôle qualité, qui n'appelle pas le LLM :

```powershell
python scripts/02b_controle_fiches.py
```

## À retenir pour l'oral

- **1 000 fiches valides sur 1 000, 0 échec, 0 nouvelle tentative**, environ 2,1 millions de jetons d'entrée. La sortie structurée `json_schema` et la validation Pydantic rendent l'extraction fiable.
- **Reprise par fichier jsonl** : chaque fiche est écrite dès qu'elle arrive, et une relance saute les `id_source` déjà faits. Elle a servi pour de vrai : arrêt au 622ᵉ avis, relance sans rien repayer.
- **Trois sortes d'issue, traitées différemment** : fiche valide, échec du modèle (journalisé, le lot continue) et quota (on attend, ce n'est pas un échec). C'est pour les distinguer que `QuotaDepasse` est une exception à part.
- **Réutilisation** : `appeler_llm` a été déplacée de l'étape 5 vers `src/llm.py` au lieu d'être recopiée. Un seul endroit gère les 429.
- **Contrôle indépendant** : le LLM ne voit pas la note, et pourtant la gravité suit la note (Spearman −0,90). Le secteur est identique à la regex dans 100 % des cas où il est écrit.
- **Température 0 ≠ déterminisme parfait** : 45 fiches sur 50 identiques à l'étape 5, et les 5 écarts portent sur des cas limites. C'est pourquoi on fige le résultat dans `data/fiches.parquet`.
- **Coût du few-shot** : les jetons d'entrée sont 30 fois plus nombreux que ceux de sortie, à cause des 5 exemples renvoyés à chaque appel. C'est le prix d'un Jaccard de 0,73 au lieu de 0,55.
