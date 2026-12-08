# Étape 9 — Application Gradio

## Objectif

Une application où les deux notions sont indispensables : le LLM transforme un avis libre en fiche, le modèle de clustering range la fiche dans un groupe.

## Lancement

Depuis la racine du dépôt, avec l'environnement virtuel activé :

```powershell
python app.py
```

Puis ouvrir http://127.0.0.1:7860.

## Les trois onglets

| Onglet | Contenu |
|---|---|
| **Analyser un avis** | Texte saisi → fiche structurée (LLM, few-shot) → groupe prédit par le modèle chargé → portrait du groupe, avec l'avis placé par une étoile sur le nuage ACP et un message quand le modèle hésite entre deux groupes. |
| **Cartographie** | Un tableau coloré groupes × familles d'aspects, des barres des groupes pour le secteur choisi, les 1 000 avis en 2D (ACP) colorés par groupe et les 6 portraits. |
| **Expériences** | Les tableaux et figures des étapes 5 et 7. |

## Choix techniques

- **Chargement unique au démarrage** : `pipeline.joblib`, `portraits.json` et les fiches. Aucun réentraînement pendant l'utilisation.
- **Fiches pré-calculées** : si le texte est exactement un avis du jeu (bouton « Avis du jeu au hasard »), on reprend sa fiche de l'étape 6 sans appeler le LLM. La démonstration reste possible sans connexion ni clé. L'écran indique l'origine de la fiche.
- **Import tardif du LLM** : `src/config.py` refuse de se charger sans clé. L'application ne l'importe qu'au moment d'analyser un texte nouveau, pour démarrer même sans clé.
- **Erreurs** : clé absente ou refusée, quota dépassé, réseau coupé, fiche invalide donnent chacun un message clair, sans plantage.
- **ACP calculée au démarrage** : elle sert seulement à dessiner, le groupe vient du modèle sauvegardé.

## « Vous êtes ici » et « le modèle hésite »

- **L'étoile** est la projection de l'avis par la même ACP que le nuage. Les points du nuage sont très légèrement décalés au hasard pour ne pas s'empiler ; l'étoile ne l'est pas.
- **L'hésitation** : on compare la distance de l'avis au centre le plus proche et au deuxième. Si la première vaut au moins 0,85 fois la seconde, on le signale. Cela concerne environ 25 % des avis du jeu, ce qui illustre que les groupes sont peu séparés. Le seuil 0,85 est un choix, pas un résultat.

## Ce qui a été vérifié

- Analyse d'un avis du jeu : fiche et groupe affichés.
- Texte nouveau sans clé : message d'erreur clair.
- Les onglets Cartographie et Expériences s'affichent ; le filtre fonctionne pour chaque secteur.
- Pour les 1 000 avis du jeu, le groupe prédit par l'application est celui de l'étape 7.

- Texte nouveau avec une clé : « Ma box coupe sans arrêt et le service client ne répond pas. » donne télécom, fiabilité technique et service client, groupe « Pannes techniques ».

## Limites

- Un texte qui n'est pas un avis négatif reçoit quand même une fiche et un groupe : K-Means range toujours dans le groupe le plus proche.
- Sans clé, seuls les avis du jeu peuvent être analysés.

## À retenir pour l'oral

- Sans le LLM, un texte nouveau ne peut pas être analysé ; sans le clustering, la fiche ne dit pas à quelle famille de problèmes elle appartient.
- Le modèle est entraîné hors de l'application, puis chargé.
- Démonstration de secours avec les fiches pré-calculées.
