# Déroulé minuté de la soutenance

Format : **15 min d'exposé, puis 5 min de questions**. C'est un cours, pas une démonstration.

La parole est tirée au sort au début. Chaque bloc ci-dessous est donc écrit pour être dit par **n'importe lequel des deux membres**. Celui qui ne parle pas tient l'ordinateur : il change les diapositives et fait la démo.

Le support est [soutenance.pptx](soutenance.pptx). Le même texte est dans les notes de chaque diapositive.

## Avant de commencer (5 min avant)

- Lancer `python app.py` et ouvrir http://127.0.0.1:7860 dans un onglet.
- Vérifier que le fichier `.env` est là (analyse d'un texte nouveau). Sans réseau, suivre le plan de secours de [demo.md](demo.md).
- Ouvrir le PowerPoint en mode présentation sur l'autre écran.
- Préparer les 3 avis de l'activité dans un fichier texte, prêts à copier ([activite.md](activite.md)).

## Vue d'ensemble

| Diapo | Sujet | Durée | Cumul | Démo ou classe |
|---|---|---|---|---|
| 1 | Titre et question de départ | 0:30 | 0:30 | |
| 2 | Le sujet et l'application | 1:30 | 2:00 | |
| 3 | Activité : remplir la fiche à la main | 2:00 | 4:00 | **classe** puis appli |
| 4 | Notion 1 : la sortie structurée | 1:30 | 5:30 | |
| 5 | Le piège : format garanti ≠ contenu juste | 1:00 | 6:30 | |
| 6 | Expérience 1 : zero-shot, few-shot, regex | 1:30 | 8:00 | **classe** + appli (onglet « Version ratée ») |
| 7 | Notion 2 : K-Means avec des assiettes | 1:30 | 9:30 | |
| 8 | Juger un clustering, et ses pièges | 1:00 | 10:30 | |
| 9 | Le piège du ton (NMI = 1) | 1:00 | 11:30 | **classe** |
| 10 | Expérience 2 : algorithme, variables, k | 1:00 | 12:30 | |
| 11 | Les 6 groupes et la démo | 1:30 | 14:00 | appli (onglet « Analyser un avis ») |
| 12 | Une limite honnête, à retenir | 1:00 | 15:00 | |

Si on prend du retard, couper dans cet ordre : la diapo 8 (dire seulement la silhouette), puis le 2ᵉ avis de la démo.

## Ce qu'on dit, diapo par diapo

### 1. Titre (0:30)

Bonjour. Aujourd'hui, on vous fait un petit cours sur deux notions d'IA, à travers une application. Question de départ : une entreprise reçoit 1 000 plaintes. Comment savoir de quoi les clients se plaignent, sans tout lire ?

### 2. Le sujet et l'application (1:30)

Un avis suit quatre étapes : le texte libre, puis une fiche remplie par un LLM, puis un groupe donné par K-Means, puis le portrait du groupe. Les données : 15 000 avis publics notés de 1 à 10, on en garde 1 000 négatifs. Les deux notions sont indispensables : sans LLM, on ne peut pas lire un texte nouveau ; sans clustering, on a 1 000 fiches isolées.

### 3. Activité (2:00)

À vous : pour chaque avis, quel secteur ? quelle gravité de 1 à 5 ? Main levée. Ensuite, on colle les avis dans l'application et on compare avec le LLM. Le détail est dans [activite.md](activite.md).

### 4. Notion 1 : la sortie structurée (1:30)

Intuition : au lieu de demander une rédaction au LLM, on lui tend un formulaire à cases. Principe : la classe Pydantic `Fiche` liste les valeurs permises ; le fournisseur oblige le JSON à suivre ce schéma ; Pydantic revérifie ; si la réponse est refusée, on la renvoie avec l'erreur. On l'utilise dès qu'un programme doit relire la réponse, ici le clustering.

### 5. Le piège (1:00)

Le schéma garantit la forme, pas le sens. On a 100 % de JSON valides, et pourtant le zero-shot prend des phrases générales pour des aspects dans 32 avis sur 50. Même à température 0, seulement 45 fiches sur 50 sont identiques d'une exécution à l'autre. Il faut donc juger le contenu sur des avis annotés à la main.

### 6. Expérience 1 (1:30)

**Classe** : on ouvre l'onglet « Version ratée contre la nôtre », avis 1794. Qui pense que la version ratée est la A ? la B ? On révèle (c'est la B). Résultat : le few-shot est meilleur ou égal partout, et l'écart solide porte sur les aspects (Jaccard 0,55 contre 0,73). Quand le secteur n'est pas écrit, le LLM le trouve 9 fois sur 10, la regex jamais.

### 7. Notion 2 : K-Means (1:30)

Le clustering range sans étiquettes : personne ne donne les familles à l'avance. Imaginez des billes sur une table : on pose k assiettes, chaque bille va à l'assiette la plus proche, on déplace chaque assiette au milieu de ses billes, et on recommence jusqu'à ce que rien ne bouge. Chez nous, une bille est une fiche : 12 colonnes à 0 ou 1, une par famille d'aspects.

### 8. Juger un clustering (1:00)

La silhouette dit si chaque avis est plus proche de son groupe que du groupe voisin. La stabilité (ARI) dit si on retrouve les mêmes groupes sur des avis non vus. Les pièges : l'échelle des variables, un k qu'il faut choisir soi-même, et des groupes qui doivent être ronds.

### 9. Le piège du ton (1:00)

**Classe** : regardez ce tableau, que représentent ces 4 groupes ? Réponse : les 4 tons, exactement (NMI = 1). Les scores sont les meilleurs de l'expérience, mais on n'apprend rien, puisqu'on avait déjà la colonne ton. On regroupe donc sur les aspects seuls.

### 10. Expérience 2 (1:00)

K-Means bat la CAH : silhouette 0,18 contre 0,13, stabilité 0,46 contre 0,31, et il sait ranger un nouvel avis. Avec le secteur, les groupes ressemblent aux secteurs, ce qu'on ne cherche pas. Il n'y a pas de coude net : on prend k = 6, le maximum de stabilité, et on le dit franchement.

### 11. Les 6 groupes et la démo (1:30)

Les 6 groupes traversent les secteurs. **Démo** : on tape « Ma box coupe sans arrêt et le service client ne répond pas. », on montre la fiche, le groupe « Pannes techniques » et l'étoile sur la carte. Puis un avis positif : K-Means range toujours quelque part, d'où l'avertissement. Le détail est dans [demo.md](demo.md).

### 12. Limite honnête (1:00)

Nos avis sont synthétiques, faits sur des gabarits : nos scores sont sans doute meilleurs que sur de vrais avis. Et la référence de l'annotateur A a été pré-remplie par règles, puis relue. À retenir : format garanti n'est pas contenu juste, et bon score n'est pas groupes utiles. Merci, place aux questions.

## Répétitions

| Répétition | Qui commence | Durée mesurée | À corriger |
|---|---|---|---|
| 1 | | | |
| 2 (rôles inversés) | | | |
