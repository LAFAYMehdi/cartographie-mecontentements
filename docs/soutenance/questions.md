# Questions probables du jury

Réponses courtes, à dire en 20 à 40 secondes. Chaque chiffre vient de `results/` ou de `docs/etapes/`.

## Les données

**1. Pourquoi 1 000 avis et pas les 7 500 avis négatifs ?**
Chaque avis coûte un appel au LLM. Les offres gratuites limitent le nombre de requêtes (environ 1 000 par jour chez Groq), et 1 000 avis suffisent pour un clustering. L'extraction a pris environ 30 minutes et 2,1 millions de jetons d'entrée.

**2. Comment avez-vous choisi ces 1 000 avis ?**
Tirage stratifié secteur × note, avec `random_state = 42`. Chaque couple secteur × note garde sa proportion, y compris les avis sans secteur écrit (204). Relancer le script redonne exactement les mêmes avis.

**3. Comment savez-vous que les avis sont synthétiques ?**
Exactement 1 500 avis par note, 5 qualificatifs seulement dans les avis négatifs (« mal géré », « décevant »…), et chaque phrase d'ouverture correspond à une plage de notes fixe. Les avis suivent un gabarit : ouverture, 2 à 4 aspects, phrases générales.

## Sorties structurées

**4. Qu'est-ce qu'une sortie structurée ?**
On impose au LLM de répondre par un JSON qui suit un schéma : des champs précis, avec des valeurs autorisées. Ici le schéma est la classe Pydantic `Fiche` : secteur parmi 25, 1 à 4 familles parmi 12, ton parmi 4, gravité de 1 à 5.

**5. Pourquoi Pydantic si le fournisseur garantit déjà le JSON ?**
Tous les fournisseurs n'appliquent pas toutes les bornes (1 à 4 aspects, gravité de 1 à 5). Pydantic revérifie. Si la réponse est refusée, on la renvoie au LLM avec l'erreur et on redemande, 3 fois au plus.

**6. Pourquoi `json_schema` plutôt que le simple mode JSON ?**
Testé avec Mistral : le mode `json_object` renvoyait un JSON valide qui recopiait la structure du schéma au lieu de remplir la fiche.

**7. Pourquoi la température 0 ?**
Le modèle prend toujours le mot le plus probable. Les réponses sont presque reproductibles, ce qu'on veut pour une extraction et pour comparer deux modes de prompt.

**8. Alors pourquoi seulement 45 fiches sur 50 identiques entre deux exécutions ?**
La température 0 rend le modèle presque déterministe, pas complètement. Chez le fournisseur, les calculs sur GPU sont faits par lots avec d'autres requêtes, et l'ordre des calculs change les résultats d'un cheveu. Quand deux réponses sont presque à égalité, le choix bascule. Les 5 écarts sont des cas limites (gravité 4 ou 5, déçu ou en colère). C'est pourquoi on a figé les fiches dans `data/fiches.parquet`.

**9. Zero-shot, few-shot : quelle différence ?**
Zero-shot : les consignes seules. Few-shot : les consignes plus 5 avis déjà annotés, que le LLM imite. Les 5 exemples sont pris hors du jeu d'évaluation, sinon on lui donnerait les réponses.

**10. Le few-shot est-il vraiment meilleur ?**
Il est meilleur ou égal partout. L'écart solide porte sur les aspects : Jaccard 0,55 contre 0,73, car le zero-shot prend des phrases générales pour des aspects (32 avis sur 50, contre 4). Sur le ton et la gravité (+8 points), c'est une tendance : sur 50 avis, 1 avis vaut 2 points, et la marge d'incertitude est d'environ ±13 points.

**11. Que coûte le few-shot ?**
+34 % de jetons d'entrée (2 143 contre 1 603 par avis), pour le même temps, environ 0,85 s par avis.

**12. Pourquoi comparer à une regex ?**
Pour vérifier que le LLM sert à quelque chose. Quand le secteur est écrit entre parenthèses, la regex fait 100 %, comme le LLM. Sur les 10 avis où il ne l'est pas, la regex trouve 0 secteur, le LLM 9.

**13. Pourquoi l'indice de Jaccard ?**
Une fiche donne un ensemble de familles, pas une seule valeur : on ne peut pas dire juste « pareil » ou « différent ». Jaccard = éléments communs divisés par éléments distincts. Référence {prix, délai}, prédiction {prix, service client} : 1 / 3 = 0,33.

**14. Qui a fait les annotations, et pourquoi le kappa ?**
50 avis : le fichier de A a été pré-rempli par règles à partir du guide, puis relu et validé ; B a annoté seul 15 avis, à la main. Le kappa de Cohen mesure l'accord corrigé du hasard : deux personnes qui répondent souvent la même valeur sont d'accord par chance. Résultat : 0,71 pour le secteur et 0,73 pour le ton (accord fort), 0,53 pour la gravité.

**15. Le LLM fait-il mieux qu'un humain ?**
Pas vraiment. Sur les familles, le LLM a un Jaccard de 0,73 avec la référence, et les deux humains 0,41 entre eux. Mais les humains étaient comparés avant discussion, le LLM est comparé à la référence discutée. Il est au moins aussi proche de la référence qu'un annotateur seul.

**16. Comment savez-vous que la gravité a du sens ?**
Le LLM ne voit pas la note de l'avis, et pourtant la gravité suit la note : corrélation de Spearman de −0,90 sur les 1 000 fiches. C'est une vérification indépendante.

## Clustering

**17. Pourquoi K-Means plutôt que la CAH ?**
À k = 6, aspects seuls, sans secteur : silhouette 0,18 contre 0,13, stabilité 0,46 contre 0,31, et des groupes plus équilibrés (le plus petit fait 120 avis contre 68). Surtout, K-Means range directement un nouvel avis au centre le plus proche, ce dont l'application a besoin.

**18. Pourquoi la silhouette ?**
On n'a pas de « bonne réponse » pour les groupes. La silhouette mesure, sans étiquettes, si chaque avis est plus proche de son groupe que du groupe voisin, de −1 à 1. On l'a complétée par la stabilité, car une bonne silhouette ne suffit pas (le piège du ton).

**19. Qu'est-ce que l'ARI et la stabilité ?**
On apprend sur 80 % des avis, on range les 20 % restants, et on compare à un clustering refait sur ces 20 % seuls. L'ARI vaut 1 si les groupes sont les mêmes, 0 si c'est le hasard. Moyenne sur 10 découpages. On obtient 0,46 : stabilité moyenne.

**20. Pourquoi k = 6 ?**
Il n'y a pas de coude net, et la silhouette monte doucement avec k. On retient le maximum de stabilité (0,46 à k = 6), la silhouette gagne peu au-delà, et 6 groupes restent lisibles. Le choix reste discutable, et on le dit.

**21. Pourquoi ne pas mettre le ton dans le clustering ?**
Avec le ton, les 4 groupes sont exactement les 4 tons (NMI = 1). Les scores sont excellents (silhouette jusqu'à 0,25, stabilité jusqu'à 1), mais on n'apprend rien : on avait déjà la colonne ton. Le ton et la gravité servent à décrire les groupes.

**22. Pourquoi sans le secteur ?**
Avec le secteur, les groupes se rapprochent des secteurs (NMI 0,49 contre 0,39), pour une stabilité identique (0,47 contre 0,46). On cherche des types de problèmes communs à plusieurs secteurs.

**23. Qu'est-ce que le NMI ?**
Une mesure de 0 à 1 : à quel point le groupe se devine à partir d'une autre colonne, par exemple le ton ou le secteur. 1 = on le devine parfaitement.

**24. Pourquoi 12 familles d'aspects et pas les 94 aspects bruts ?**
94 colonnes presque toujours à 0, propres à chaque secteur : « literie » n'existe qu'à l'hôtel. Deux avis qui reprochent la même chose avec des mots différents ne se ressembleraient pas. Les 12 familles sont communes à tous les secteurs.

**25. Faut-il standardiser les variables ?**
K-Means utilise des distances : une colonne à grands nombres écraserait les autres. Nos 12 colonnes valent toutes 0 ou 1, donc elles ont la même échelle.

**26. Le graphique ACP montre des groupes mélangés : est-ce grave ?**
L'ACP garde seulement 30 % de l'information (16 % + 14 %). Des groupes qui se chevauchent sur le dessin peuvent être séparés dans les autres dimensions. Mais la silhouette de 0,18 confirme que les groupes sont peu séparés.

## L'application

**27. Que se passe-t-il pour un avis positif ?**
K-Means range toujours un avis dans le groupe le plus proche. Si la gravité vaut 1, l'application affiche « Peu ou pas de mécontentement » : aucun des 1 000 avis du jeu n'a la gravité 1. Devant « bonjour », le LLM invente des aspects (le schéma en impose au moins un) ; l'application vérifie qu'un mot relevé figure dans le texte, sinon elle refuse de classer.

**28. Que veut dire « le modèle hésite » ?**
On compare la distance de l'avis au centre le plus proche et au deuxième. Si la première vaut au moins 0,85 fois la seconde, on prévient. Cela concerne environ 25 % des avis du jeu. Le seuil 0,85 est un choix, pas un résultat.

**29. Le modèle est-il réentraîné à chaque avis ?**
Non. Il est entraîné hors de l'application par `scripts/05_train_clustering.py`, sauvegardé avec `joblib.dump` dans `models/pipeline.joblib`, et chargé une fois au démarrage.

**30. Où est la clé d'API ?**
Dans un fichier `.env` à la racine, lu par `src/config.py` avec `python-dotenv`. `.env` est exclu par le `.gitignore` et n'a jamais été committé ; le dépôt contient seulement `.env.example`, sans clé. Sans clé, l'application démarre quand même : les avis du jeu ont une fiche pré-calculée.

**31. Et si le LLM change ou tombe en panne ?**
Le fournisseur peut modifier `mistral-small-latest`. Les réponses sont donc mises en cache et committées (`data/etape5_reponses_llm.jsonl`, `data/fiches.jsonl`) : nos résultats se relancent sans clé. En cas de panne, de quota dépassé ou de clé refusée, l'application affiche un message clair, sans planter. Changer de fournisseur demande seulement de modifier les trois variables du `.env`.
