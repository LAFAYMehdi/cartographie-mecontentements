# Étape 4 — Jeu d'évaluation annoté à la main

## Objectif

Construire la **vérité terrain** de l'expérience générative : 50 avis pour lesquels on connaît la « bonne » fiche (secteur, familles d'aspects, aspects bruts, ton, gravité). À l'étape 5, on comparera à ces fiches celles que produit le LLM (zero-shot et few-shot) et celles d'une simple regex pour le secteur.

Sans cette référence, on ne peut pas dire si le LLM se trompe : on verrait seulement qu'il produit un JSON valide. L'étape 3 a montré que « valide » ne veut pas dire « juste ».

## Fichiers

| Fichier | Rôle |
|---|---|
| `scripts/03a_selection_annotation.py` | Tire les 50 avis et crée les fichiers vides à remplir. |
| `docs/guide_annotation.md` | Guide d'annotation : définitions, règles de décision, exemples, explication du kappa. |
| `data/annotation/selection.csv` | Les 50 avis tirés, avec leur note et leur secteur regex (pour contrôler le tirage). |
| `data/annotation/annotateur_A.csv` | Les 50 avis annotés par le membre A. |
| `data/annotation/annotateur_B.csv` | Les 15 avis en double, annotés par le membre B. |
| `data/annotation/desaccords.csv` | Les 37 désaccords entre A et B, avec la valeur retenue après discussion. |
| `scripts/03b_verifier_annotations.py` | Valide les annotations, mesure l'accord, produit le fichier de référence. |
| `data/annotations.csv` | **Le fichier de référence** : 50 fiches validées, utilisé à l'étape 5. |

Tous les CSV utilisent le séparateur `;` et l'encodage UTF-8 avec BOM, pour s'ouvrir directement dans Excel ou LibreOffice Calc. Dans `annotations.csv`, les champs `aspects` et `aspects_bruts` sont des listes écrites dans une seule cellule, éléments séparés par `;` (par exemple `prix_facturation;service_client`).

## Méthode de sélection

Le script `03a_selection_annotation.py` part de l'échantillon de l'étape 2 (`data/sample.parquet`, 1 000 avis négatifs).

1. **On retire les 5 avis du few-shot** (`data/few_shot.json`). Le LLM les voit dans son prompt en mode few-shot : les garder reviendrait à lui donner les réponses. Un `assert` le vérifie.
2. **Tirage stratifié par note** : `groupby("rating").sample(n)` tire le même nombre d'avis dans chaque note de 1 à 5. On obtient 10 avis par note, donc toutes les notes sont représentées, y compris les avis mitigés (note 5).
3. **10 avis sans secteur entre parenthèses** (2 par note) et 40 avec secteur (8 par note). Environ 20 % de l'échantillon n'a pas de secteur écrit : on garde à peu près cette proportion. Ces avis sont les plus intéressants pour l'étape 5, car la regex ne peut pas y trouver le secteur et le LLM doit le déduire.
4. **15 avis en double annotation** (3 par note), pris parmi les 50 : A et B les annotent séparément pour mesurer l'accord.
5. **Ordre mélangé** dans les fichiers à remplir, et ni la note ni le secteur regex n'y figurent : l'annotateur juge sur le texte seul, comme le LLM.

`random_state=42` (comme à l'étape 2) : relancer le script redonne les mêmes 50 avis.

Résultat : 10 avis par note, 10 sans secteur écrit, 20 secteurs sur 25 écrits entre parenthèses (manquent assurance, culture, mode, e-commerce et éducation/formation). Le tirage est stratifié par note, pas par secteur : avec 40 avis pour 25 secteurs, on ne pouvait de toute façon pas en avoir plusieurs par secteur.

## Le guide d'annotation

`docs/guide_annotation.md` reprend mot pour mot les définitions de `src/schema.py` : les 25 secteurs, les 12 familles, les 4 tons et l'échelle de gravité. C'est indispensable : si les humains et le LLM n'appliquent pas les mêmes définitions, on mesure un écart de consignes et pas une erreur du LLM.

Il ajoute 9 règles pour les cas ambigus. Les plus importantes :

- **Les phrases générales ne sont pas des aspects** (« Manque de rigueur et de suivi », « La communication est confuse ») : elles reviennent dans tous les secteurs.
- **La table `data/correspondance_aspects.csv` est la référence par défaut** pour ranger un aspect dans une famille ; on ne s'en écarte que si le contexte l'impose.
- **Plusieurs indices de gravité** : le niveau le plus élevé l'emporte.
- **Ton et gravité sont indépendants** : un client peut être `decu` avec une gravité 4.

## Déroulement

1. Le membre A a annoté les 50 avis. Son fichier a été pré-rempli par règles à partir du guide, puis relu et validé ligne par ligne par les deux membres.
2. Le membre B a annoté seul les 15 avis en double, à la main, sans voir le fichier de A.
3. `03b_verifier_annotations.py` a validé chaque ligne avec le modèle `Fiche` (une valeur hors liste ou une gravité hors bornes est signalée avec son numéro de ligne), puis mesuré l'accord.
4. Les deux membres ont discuté des 37 désaccords et écrit la valeur retenue dans `desaccords.csv`.
5. `03b_verifier_annotations.py --finaliser` a appliqué ces décisions au fichier de A, revalidé les 50 fiches et écrit `data/annotations.csv`.

Les fichiers de A et B ne sont jamais modifiés par le script : la mesure d'accord reste reproductible après la résolution.

## Accord inter-annotateurs

### Les mesures

- **Pourcentage d'accord** : part des avis où A et B ont mis la même valeur.
- **Kappa de Cohen** : le pourcentage d'accord corrigé du hasard.

  κ = (accord observé − accord attendu par hasard) / (1 − accord attendu par hasard)

  L'accord attendu par hasard se calcule à partir de la fréquence de chaque valeur chez chaque annotateur. Exemple : si A et B mettent tous les deux `decu` à 80 % des avis, ils tombent d'accord sur 0,8 × 0,8 = 64 % des avis même en répondant au hasard. Un accord de 70 % serait alors à peine meilleur que le hasard, et le kappa le montre (κ ≈ 0,17), alors que le pourcentage seul paraît bon. κ = 1 : accord parfait ; κ = 0 : pas mieux que le hasard.
- **Kappa pondéré** (gravité seulement) : la gravité est une échelle ordonnée, donc un écart 4 contre 5 est moins grave qu'un écart 2 contre 5. Le kappa pondéré linéairement en tient compte.
- **Indice de Jaccard** (familles d'aspects) : chaque annotateur donne un *ensemble* de familles, on ne peut pas dire simplement « pareil » ou « différent ». Jaccard = éléments communs / éléments distincts. A = {prix, délai}, B = {prix, service_client} → 1 / 3 = 0,33.

Lecture habituelle du kappa (Landis et Koch, 1977) : < 0,20 faible ; 0,21–0,40 passable ; 0,41–0,60 modéré ; 0,61–0,80 fort ; > 0,80 presque parfait.

### Les chiffres (15 avis)

| Champ | Accord | Kappa | Lecture |
|---|---|---|---|
| secteur | 73,3 % | 0,71 | fort |
| ton | 80,0 % | 0,73 | fort |
| gravité | 66,7 % | 0,53 (pondéré : 0,67) | modéré (fort en pondéré) |
| familles d'aspects | Jaccard moyen 0,41 | — | 1 avis sur 15 avec exactement les mêmes familles |

### Interprétation

- **Secteur** : les 4 désaccords portent tous sur des avis **sans parenthèses**. Quand le secteur est écrit, A et B sont toujours d'accord. Déduire le secteur est difficile, même pour un humain : c'est exactement ce que l'étape 5 testera sur le LLM. Pour trancher, on a cherché dans les 15 000 avis du jeu dans quel secteur apparaît chaque aspect : `encaissement` n'apparaît qu'en retail, `dates` et `fraîcheur` qu'en alimentaire, `ponctualité` qu'en transport, `virement` qu'en banque. Pour l'avis 10233 (`virement`, `application`), ni A (`application mobile`) ni B (`logiciel/SaaS`) n'avaient raison : la valeur retenue est `banque`.
- **Ton** : bon accord, car le ton suit surtout la phrase d'ouverture du gabarit (« Une honte », « Beaucoup de soucis »…), que le guide relie explicitement à un ton. Le seul cas vraiment ambigu est « Expérience compliquée… Difficile de recommander », que le guide ne cite pas (avis 10366, retenu : `agace`).
- **Gravité** : dans les 5 désaccords, B a toujours mis une gravité plus haute que A, presque toujours d'un seul niveau (4 au lieu de 3, 5 au lieu de 4 ; un seul écart de deux niveaux, 3 contre 5 pour l'avis 9876). C'est pourquoi le kappa pondéré (0,67) est nettement meilleur que le kappa simple (0,53) : les désaccords sont des écarts de degré, pas des contresens. En appliquant l'ancrage du guide (« Je ne recommande pas » = 3, « Je déconseille fortement » = 4), on a retenu la valeur de A dans tous ces cas.
- **Familles d'aspects** : c'est le champ le plus faible (Jaccard 0,41). La cause principale est identifiée : B a pris des **phrases générales** pour des aspects (`suivi`, `rigueur`, `réponse`, `communication`…), ce qui ajoutait `service_client` ou `communication_information`. Le guide l'interdit (règle 2), mais la règle s'est révélée facile à oublier. Le LLM risque de faire la même erreur : l'étape 3 l'avait déjà observé en zero-shot sur l'avis 3.
- **Aspects bruts** : plusieurs désaccords ne sont que des fautes de frappe ou d'accent (`fraicheur`, `hygiene`, `mode_emploi`). Ce n'est pas mesuré par un kappa, mais l'étape 5 devra comparer les aspects bruts avec indulgence (minuscules, sans accents) pour ne pas compter ces écarts comme des erreurs du LLM.

### Ce qu'on retient pour l'étape 5

- Sur le secteur et le ton, l'accord humain est fort : on peut exiger du LLM une exactitude élevée.
- Sur les familles, deux humains n'atteignent qu'un Jaccard de 0,41 avant discussion. Un LLM autour de cette valeur ne serait donc pas « mauvais » : il ferait aussi bien qu'un annotateur seul. La référence finale, elle, est issue de la discussion et du guide.
- Sur la gravité, il faut regarder aussi l'écart moyen (en niveaux), pas seulement l'exactitude.

## Le fichier de référence

`data/annotations.csv` : 50 fiches, toutes valides selon `Fiche`.

- **Tons** : 14 `agace`, 14 `en_colere`, 12 `decu`, 10 `mitige`.
- **Gravité** : 10 de niveau 2, 11 de niveau 3, 14 de niveau 4, 15 de niveau 5 ; aucun avis de niveau 1.
- **Familles** : les 12 sont présentes au moins une fois, de 16 avis (`prix_facturation`) à 1 seul (`proprete_hygiene`).
- **Cohérence avec la note** (qui n'était pas montrée aux annotateurs) : les notes 1–2 ont une gravité 4 ou 5, les notes 3–4 une gravité 3 ou 4, la note 5 une gravité 2 et le ton `mitige`. L'annotation suit donc bien la note, sans l'avoir vue.

## Limites

- **50 avis, 15 en double** : c'est peu. Avec 15 avis, un seul désaccord fait varier le kappa de plusieurs points ; il sert à repérer les champs mal définis, pas à donner une mesure précise.
- **Avis synthétiques** : les avis suivent des gabarits, donc le ton et la gravité dépendent surtout des phrases d'ouverture et de fin. L'accord serait sans doute plus faible sur de vrais avis.
- **Gravité 1 absente** : les 10 avis mitigés (note 5) ont tous été classés en 2, car leurs phrases (« Je reste partagé », « Quelques points à revoir »…) correspondent au niveau 2 du guide. L'étape 5 ne pourra pas tester le niveau 1.
- **Proximité avec la table de correspondance** : la référence suit `correspondance_aspects.csv` pour les familles. Un LLM qui s'en écarte pour une raison défendable (le contexte) sera compté comme une erreur.
- **5 secteurs non représentés** par une parenthèse dans les 50 avis.

## Comment relancer

Depuis la racine du dépôt, avec l'environnement virtuel activé :

```bash
# Refaire le tirage (refuse d'écraser des fichiers d'annotation existants)
python scripts/03a_selection_annotation.py

# Valider les annotations, mesurer l'accord, lister les désaccords
python scripts/03b_verifier_annotations.py

# Appliquer les décisions de desaccords.csv et écrire data/annotations.csv
python scripts/03b_verifier_annotations.py --finaliser
```

Pour lire la référence en Python (étape 5) :

```python
import pandas as pd

reference = pd.read_csv("data/annotations.csv", sep=";", encoding="utf-8-sig")
reference["aspects"] = reference["aspects"].str.split(";")
reference["aspects_bruts"] = reference["aspects_bruts"].str.split(";")
```
