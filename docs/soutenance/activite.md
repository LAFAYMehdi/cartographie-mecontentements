# Activité de participation (2 min, diapo 3)

## But

Faire sentir à la classe le travail du LLM : remplir une fiche à partir d'un texte, **sans que le secteur soit écrit**. On voit ensuite que le LLM se trompe là où un humain hésite aussi.

## Les 3 avis

Ce sont de vrais avis du jeu, tirés des 50 avis annotés à la main. Aucun n'écrit son secteur entre parenthèses.

| | Avis (à copier tel quel) |
|---|---|
| A | `Pas mal. réseau correct mais pas parfait ; débit correct mais pas parfait. À revoir avant de recommander.` |
| B | `Passez votre chemin. dates décevant ; fraîcheur mal géré. À éviter absolument.` |
| C | `Catastrophique. conseil mal géré ; prix décevant ; encaissement problématique ; accueil décevant. Plus jamais.` |

## Déroulement

1. **(20 s)** Lire l'avis A. Demander : « Quel secteur ? » Laisser 2 ou 3 réponses. Puis : « Gravité de 1 à 5 ? Levez autant de doigts. »
2. **(20 s)** Pareil pour B.
3. **(20 s)** Pareil pour C. On s'attend à de l'hésitation : c'est voulu.
4. **(60 s)** Coller les trois avis l'un après l'autre dans l'onglet « Analyser un avis », bouton « Analyser ». Ce sont des avis du jeu : leur fiche est **pré-calculée**, la réponse est immédiate et marche **sans réseau**. L'écran l'indique : « fiche pré-calculée à l'étape 6 ».

## Les réponses

| | Référence humaine | Ce que répond le LLM | Groupe dans l'application |
|---|---|---|---|
| A | télécom, fiabilité technique, mitigé, gravité 2 | pareil | Pannes techniques |
| B | alimentaire, qualité du produit, en colère, gravité 5 | pareil, plus « délais et disponibilité » pour le mot « dates » | Produit de mauvaise qualité |
| C | **retail**, personnel, prix, délais, en colère, gravité 5 | **restaurant**, personnel, prix, démarches, en colère, gravité 5 | Prix et facturation |

## Ce qu'on en tire (à dire en conclusion de l'activité)

- **A et B** : le secteur se devine grâce aux mots (« réseau », « débit » → télécom ; « fraîcheur » → alimentaire). Le LLM fait pareil, et la gravité suit les phrases fortes (« À éviter absolument » → 5).
- **C** : le LLM répond restaurant. Pour trancher, nous avons dû chercher dans les 15 000 avis : le mot « encaissement » n'apparaît qu'en retail. Le LLM ne peut pas le savoir. C'est la seule erreur de secteur du LLM sur les 50 avis (étape 5).
- Transition vers la diapo 4 : « Le LLM vient de remplir un formulaire. Comment on l'oblige à le faire proprement ? »

## Deuxième moment de participation (diapo 9, 30 s)

Montrer le tableau « tons × groupes » sans la réponse. Demander : « Que représentent ces 4 groupes ? » La bonne réponse arrive vite : les 4 tons. Cela prépare l'idée « un bon score ne suffit pas ».

Le même tableau est dans l'application, onglet « Version ratée contre la nôtre », partie 2, avec la réponse cachée dans « La réponse ».
