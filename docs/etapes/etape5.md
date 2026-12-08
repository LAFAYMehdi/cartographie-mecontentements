# Étape 5 — Expérience générative : évaluation de l'extraction

## Objectif

Choisir **sur une base mesurée** la façon d'extraire les fiches des 1 000 avis à l'étape 6.

On compare trois méthodes sur les 50 avis annotés à la main à l'étape 4 (`data/annotations.csv`) :

| Méthode | Ce qu'elle fait |
|---|---|
| **zero-shot** | Le LLM reçoit les consignes et le schéma JSON de `Fiche`, sans exemple. |
| **few-shot** | Mêmes consignes, plus 5 avis déjà annotés (`data/few_shot.json`) que le LLM imite. |
| **regex** | Base de comparaison pour le **secteur seulement** : on lit le texte entre parenthèses dans « pour ce service (hôtel) ». |

La regex répond à la question « le LLM sert-il vraiment à quelque chose ? ». Si une règle de 30 caractères faisait aussi bien, le LLM serait inutile pour ce champ.

Modèle : `mistral-small-latest`, température 0, sortie structurée `json_schema` (voir étape 3).

## Fichiers créés ou modifiés

| Fichier | Rôle |
|---|---|
| `scripts/04_eval_extraction.py` | Le script de l'expérience : appels au LLM avec cache, métriques, erreurs, figures. |
| `src/llm.py` | `extraire_fiche` reçoit un paramètre facultatif `journal` : un dictionnaire où la fonction écrit le nombre de tentatives et les jetons consommés. Sans ce paramètre, rien ne change pour les autres scripts. |
| `data/etape5_reponses_llm.jsonl` | Le **cache** : les 100 réponses du LLM (50 avis × 2 modes), une ligne JSON par réponse, avec durée et jetons. Commité, pour que le correcteur retrouve nos chiffres sans clé d'API. |
| `results/etape5_comparaison.csv` | Le tableau comparatif : une ligne par métrique, une colonne par méthode. |
| `results/etape5_erreurs.csv` | Une ligne par erreur : méthode, avis, champ, référence, prédiction, remarque, texte. |
| `results/etape5_comparaison.png` | Les scores des trois méthodes côte à côte. |
| `results/etape5_confusions.png` | Les matrices de confusion du ton et de la gravité, pour chaque mode. |

Le plan prévoyait le nom `03_eval_extraction.py` ; le préfixe `03` étant déjà pris par les scripts d'annotation de l'étape 4, le script s'appelle `04_eval_extraction.py`.

## Fonctionnement pas à pas

1. **Lecture de la référence** (`charger_reference`) : le code donné à la fin de `etape4.md`. Les listes (`aspects`, `aspects_bruts`) sont découpées sur `;`. On y ajoute le secteur trouvé par la regex et une colonne `avec_parentheses`.
2. **Appels au LLM avec cache** (`extraire_avec_cache`) :
   - le cache est lu au démarrage ; une réponse déjà présente pour le couple (mode, `id_source`) n'est **pas** redemandée ;
   - chaque nouvelle réponse est écrite dans le fichier **dès qu'elle arrive**. Si le script plante au 30ᵉ avis, on ne repaie pas les 29 premiers ;
   - pause de 1,5 s entre deux appels, pour rester sous la limite de requêtes de l'offre gratuite de Mistral ;
   - erreur 429 (quota dépassé) : le SDK `openai` réessaie déjà seul 5 fois (`max_retries=5` dans `src/llm.py`). Si ça ne suffit pas, le script attend 30 s et recommence, 3 fois au plus. Une erreur 429 n'est pas une erreur du modèle : elle n'est jamais comptée dans les résultats ;
   - chaque appel est chronométré (`time.perf_counter`) ; les jetons viennent du champ `usage` de la réponse de l'API.
3. **Métriques** (`metriques_fiche`, `metriques_secteur`) : calculées pour chaque mode, puis le secteur seul pour la regex.
4. **Analyse des erreurs** (`lister_erreurs`) : chaque différence avec la référence devient une ligne du CSV. Une remarque nomme l'erreur typique quand le script sait la reconnaître.
5. **Figures** et affichage du tableau dans le terminal.

Deux auto-contrôles (`assert`) vérifient au chargement les fonctions `normaliser` et `jaccard` : si elles étaient fausses, toutes les métriques le seraient.

## Les métriques, expliquées

**Exactitude** (secteur, ton, gravité) : part des avis où la prédiction est exactement la référence. 45 avis justes sur 50 → 0,90.

**Exactitude du secteur avec / sans parenthèses** : on la calcule séparément sur les 40 avis où le secteur est écrit et sur les 10 où il faut le déduire. Le chiffre global cache tout : la regex fait 0,80 au global, mais 1,00 et 0,00 selon le groupe.

**Gravité à ±1** : part des avis où la gravité prédite est à un niveau au plus de la référence. Référence 4, prédiction 5 : juste à ±1, faux en exact. La gravité est une **échelle ordonnée** : se tromper d'un niveau est moins grave que confondre 2 et 5.

**Écart absolu moyen (MAE)** : moyenne de |prédiction − référence|. Prédictions 5, 3, 4 pour une référence 4, 4, 4 → (1 + 1 + 0) / 3 = 0,67 niveau. On ajoute le **biais moyen** (même calcul sans valeur absolue) : positif, le LLM surestime ; proche de 0, il ne penche d'aucun côté.

**Indice de Jaccard** (familles d'aspects) : chaque fiche donne un *ensemble* de familles. Jaccard = familles communes / familles distinctes. Référence {prix, délai}, prédiction {prix, service_client} → 1 / 3 = 0,33. On fait la moyenne sur les 50 avis.

**Précision et rappel** (familles) : ils disent *quel genre* d'erreur le LLM fait.
- Précision = part des familles prédites qui sont justes. Prédiction {prix, délai, service_client}, référence {prix, délai} → 2 / 3 = 0,67 : le LLM **ajoute** des familles.
- Rappel = part des familles attendues qui sont trouvées. Prédiction {prix}, référence {prix, délai} → 1 / 2 = 0,5 : le LLM **oublie** des familles.

**Jaccard des aspects bruts** : même calcul sur les mots recopiés de l'avis, après **normalisation** (minuscules, sans accents, `normaliser`). « Fraîcheur » et « fraicheur » comptent comme identiques : l'étape 4 a montré que ces écarts ne sont pas des erreurs de fond.

**Coût** : part des réponses valides du premier coup, nombre de nouvelles tentatives, temps moyen par avis, jetons d'entrée (le prompt) et de sortie (la réponse) par avis.

**Matrice de confusion** : un tableau référence × prédiction. La diagonale compte les bonnes réponses ; une case hors diagonale montre *quelle* valeur est prise pour *quelle* autre.

## Résultats

### Tableau comparatif (`results/etape5_comparaison.csv`)

| Métrique | zero-shot | few-shot | regex |
|---|---|---|---|
| Secteur, 50 avis | 0,98 | 0,98 | 0,80 |
| Secteur, 40 avis avec parenthèses | 1,00 | 1,00 | 1,00 |
| Secteur, 10 avis sans parenthèses | 0,90 | 0,90 | **0,00** |
| Ton | 0,64 | **0,72** | — |
| Gravité exacte | 0,62 | **0,70** | — |
| Gravité à ±1 | 0,92 | **1,00** | — |
| Gravité, écart absolu moyen | 0,46 | **0,30** | — |
| Gravité, biais moyen | +0,26 | +0,02 | — |
| Familles, Jaccard moyen | 0,55 | **0,73** | — |
| Familles, précision | 0,61 | **0,78** | — |
| Familles, rappel | 0,77 | **0,89** | — |
| Familles exactement identiques | 0,26 | **0,46** | — |
| Aspects bruts, Jaccard | 0,56 | **0,97** | — |
| JSON valide du premier coup | 1,00 | 1,00 | — |
| Nouvelles tentatives / échecs | 0 / 0 | 0 / 0 | — |
| Temps moyen par avis | 0,86 s | 0,83 s | ~0 |
| Jetons d'entrée par avis | 1 603 | 2 143 | 0 |
| Jetons de sortie par avis | 79 | 68 | 0 |

![Comparaison](../../results/etape5_comparaison.png)

### Interprétation, champ par champ

**Secteur : le LLM bat nettement la regex, là où on l'attendait.** Quand le secteur est écrit, tout le monde a 100 %. Sur les 10 avis sans parenthèses, la regex ne répond rien (0 %), le LLM en trouve 9 (90 %) en déduisant le secteur des aspects (« débit », « box » → télécom). La seule erreur est la même dans les deux modes : l'avis 2837 (« conseil ; prix ; encaissement ; accueil ») est en `retail` dans la référence ; le LLM répond `immobilier` (zero-shot) ou `restaurant` (few-shot). L'indice décisif, `encaissement`, n'apparaît qu'en retail dans le jeu complet ; un humain l'a trouvé en cherchant dans les 15 000 avis, le LLM ne peut pas le savoir. Zero-shot et few-shot font exactement pareil sur ce champ.

**Aspects bruts : la plus grosse différence de l'expérience.** 0,56 en zero-shot contre 0,97 en few-shot. En zero-shot, le LLM recopie les **phrases générales** du gabarit comme des aspects : « suivi », « rigueur », « réponse rapide », « relances », « solution »… (32 avis sur 50 concernés). La consigne du schéma l'interdit pourtant (« Ne pas y mettre les phrases générales de l'avis »), mais une consigne écrite ne suffit pas : ce sont les **exemples** qui la font respecter (4 avis concernés en few-shot). C'est exactement l'erreur de l'annotateur B à l'étape 4.

**Familles : few-shot nettement meilleur, et au-dessus de l'accord humain.** Jaccard 0,73 contre 0,55 ; les deux dépassent le Jaccard de 0,41 entre deux humains de l'étape 4. La cause des erreurs du zero-shot découle du point précédent : les phrases générales ajoutent des familles en trop, surtout `service_client` (27 fois) et `communication_information` (20 fois). C'est pourquoi sa **précision** est basse (0,61) : il ajoute plus qu'il n'oublie. En few-shot, il reste surtout `communication_information` en trop (11 fois) et `confort_equipement` oublié (7 fois).

Attention à la comparaison avec 0,41 : les deux humains étaient comparés **entre eux, avant discussion**, alors que le LLM est comparé à la référence **après discussion**. Le LLM ne « bat » donc pas un humain ; il est au moins aussi proche de la référence qu'un annotateur seul.

**`qualite_produit` partout ? Non.** Le problème observé au début du projet (README) a disparu : `qualite_produit` est prédit dans 9 avis (zero-shot) et 10 (few-shot), pour 10 dans la référence. Il n'est en trop que dans 2 avis par mode. La séparation bien / service de l'étape 3 (`qualite_produit` / `qualite_prestation`) a fonctionné.

**Gravité : le zero-shot surestime, le few-shot ne penche plus.** Biais +0,26 en zero-shot (14 surestimations, dont 4 écarts de deux niveaux, 3 → 5) contre +0,02 en few-shot (8 surestimations, 7 sous-estimations, jamais plus d'un niveau d'écart : 100 % à ±1). Les matrices de confusion montrent que les gravités 2 et 5 sont toujours justes : elles correspondent à des phrases très marquées (« Je reste partagé », « À fuir »). Tout se joue entre 3 et 4. Le few-shot a même tendance à ramener des 4 à 3 (7 avis) : la frontière « Je ne recommande pas » (3) / « Je déconseille fortement » (4) reste difficile.

**Ton : même schéma.** `mitige` et `en_colere` sont toujours justes (10/10 et 14/14). Les erreurs sont toutes entre `decu`, `agace` et `en_colere`. Le zero-shot prend 6 avis `decu` pour `en_colere` (il surestime l'émotion, comme la gravité) ; le few-shot confond surtout `agace` et `decu` (6 avis). Ces deux tons sont proches, et l'étape 4 avait aussi montré une hésitation humaine sur ce point.

![Matrices de confusion](../../results/etape5_confusions.png)

**Format et coût.** 100 % de JSON valides du premier coup dans les deux modes, aucune nouvelle tentative : la sortie structurée `json_schema` de l'étape 3 garantit le format. Le temps est le même (≈ 0,85 s par avis, dominé par le réseau). Le few-shot coûte **540 jetons d'entrée de plus par avis** (+34 %), à cause des 5 exemples recopiés dans chaque appel, mais produit des réponses un peu plus courtes (68 jetons de sortie contre 79), car il n'ajoute plus les phrases générales.

### Une différence est-elle significative ?

Avec 50 avis, **1 avis = 2 points**. Il faut donc être honnête :

- **Secteur** : aucune différence entre les modes (les mêmes 49 avis justes).
- **Ton** (+8 points) : 4 avis justes en few-shot seulement, 0 dans l'autre sens. C'est une tendance, pas une preuve : 4 avis sur 50, c'est peu.
- **Gravité exacte** (+8 points) : 6 avis justes en few-shot seulement, 2 en zero-shot seulement. Écart net de 4 avis : tendance, pas preuve. En revanche le **biais** (+0,26 contre +0,02) et la disparition des écarts de deux niveaux vont dans le même sens.
- **Aspects bruts** (0,56 → 0,97) et **familles** (0,55 → 0,73) : là, l'écart est large et s'explique par un mécanisme identifié (les phrases générales, 32 avis contre 4). C'est la seule différence qu'on peut considérer comme solide.

Ordre de grandeur : sur 50 avis, une exactitude de 0,70 a une marge d'incertitude d'environ ±13 points (intervalle de confiance à 95 %, 1,96 × √(0,7 × 0,3 / 50)). Les écarts sur le ton et la gravité sont plus petits que cette marge.

## Configuration retenue pour l'étape 6

**LLM `mistral-small-latest` en few-shot (5 exemples), température 0, sortie `json_schema`.**

Pourquoi :

1. **Qualité** : few-shot est meilleur ou égal sur **tous** les champs, et nettement meilleur sur ce qui compte le plus pour la suite. Le clustering de l'étape 7 se fait sur les **familles d'aspects** : avec le zero-shot, `service_client` et `communication_information` seraient ajoutés à tort à plus de la moitié des avis, et formeraient de faux groupes.
2. **Coût** : +540 jetons par avis, soit environ 2,1 millions de jetons d'entrée pour 1 000 avis au lieu de 1,6 million. Avec l'offre gratuite de Mistral, c'est un coût en quota, pas en euros, et il reste raisonnable.
3. **Temps** : identique (≈ 0,85 s par appel). Avec la pause de 1,5 s, les 1 000 avis prendront environ 40 minutes.
4. **Fiabilité** : 0 échec, 0 nouvelle tentative sur 100 appels.

La regex est écartée : elle ne sait faire que le secteur, et rate 20 % des avis. On pourrait l'utiliser pour économiser le LLM sur les avis avec parenthèses, mais le LLM doit de toute façon être appelé pour les autres champs, et il a déjà 100 % sur ces avis.

Points à surveiller à l'étape 6 : la confusion `decu` / `agace`, la frontière de gravité 3 / 4, et `communication_information` ajouté en trop.

## Limites

- **50 avis seulement** : les différences de quelques avis ne sont pas significatives (voir plus haut). Le choix du few-shot repose surtout sur les aspects et les familles, où l'écart est large.
- **Avis synthétiques** : générés par gabarits. Le ton et la gravité dépendent surtout des phrases d'ouverture et de fin, et les aspects sont toujours dans le 2ᵉ segment. Sur de vrais avis, les scores seraient sans doute plus bas, et l'écart entre zero-shot et few-shot pourrait changer.
- **Gravité 1 absente de la référence** : on ne sait pas si le LLM reconnaîtrait une gêne mineure. Les matrices montrent qu'il ne prédit jamais 1, ce qui est cohérent mais non testé.
- **Référence proche de la table de correspondance** : les familles de référence suivent `correspondance_aspects.csv`. Un LLM qui s'en écarte pour une raison défendable (le contexte) est compté comme une erreur.
- **Ton et gravité** : la référence elle-même n'est pas parfaite (kappa humain 0,73 pour le ton, 0,53 pour la gravité). On ne peut pas exiger du LLM beaucoup plus que l'accord entre deux humains.
- **Un seul modèle, un seul lancement** : la température 0 rend les réponses presque reproductibles, mais Mistral peut mettre à jour `mistral-small-latest`. Le cache fige nos réponses ; supprimer le fichier relancerait l'expérience sur la version actuelle du modèle.
- **Le few-shot voit 5 exemples** retirés du jeu d'évaluation (vérifié à l'étape 4) : pas de fuite, mais ces 5 exemples orientent les choix (par exemple le traitement des phrases générales).

## Comment relancer

Depuis la racine du dépôt, avec l'environnement virtuel activé et un fichier `.env` rempli :

```bash
python scripts/04_eval_extraction.py
```

- Avec le cache commité, le script **n'appelle pas** le LLM et recalcule les résultats en quelques secondes.
- Pour refaire l'expérience avec un autre modèle : changer `LLM_MODEL` dans `.env` et **supprimer** `data/etape5_reponses_llm.jsonl` (sinon les anciennes réponses sont réutilisées). Il faut alors 100 appels, environ 5 minutes.
- Si le script s'arrête (quota, réseau), le relancer : il reprend là où il s'était arrêté.

## À retenir pour l'oral

- **Question posée** : zero-shot ou few-shot pour extraire les 1 000 fiches ? Réponse mesurée sur 50 avis annotés à la main.
- **Le LLM sert vraiment** : sur les avis sans parenthèses, la regex trouve 0 secteur sur 10, le LLM 9 sur 10.
- **Valide ne veut pas dire juste** : 100 % de JSON valides dans les deux modes, mais des contenus très différents. La sortie structurée garantit le format, pas le sens.
- **Les exemples font respecter les consignes** : la consigne « pas de phrases générales » était écrite dans le schéma, le zero-shot l'ignorait dans 32 avis sur 50, le few-shot dans 4. Aspects bruts : Jaccard 0,56 → 0,97.
- **Few-shot retenu** : meilleur ou égal partout, gravité sans biais (+0,02 contre +0,26) et jamais à plus d'un niveau, pour +34 % de jetons d'entrée et le même temps.
- **Honnêteté statistique** : sur 50 avis, 1 avis = 2 points. Les +8 points sur le ton et la gravité sont des tendances ; seul l'écart sur les aspects est solide, car il est large et expliqué.
- **Comparaison humaine** : Jaccard familles 0,73 pour le LLM few-shot contre 0,41 entre deux humains avant discussion ; mais le LLM est comparé à la référence discutée, pas à un autre humain.
- **Pourquoi la MAE en plus de l'exactitude** : la gravité est ordonnée ; se tromper d'un niveau n'est pas comme se tromper de quatre.
- **Pourquoi un cache** : chaque appel coûte du quota ; le cache rend le script relançable sans repayer, et rend nos résultats vérifiables par le correcteur.
