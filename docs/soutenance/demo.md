# Démo en direct

Tous les résultats ci-dessous ont été obtenus en lançant l'application le 17 décembre 2026, avec `mistral-small-latest`. Comme le LLM n'est pas parfaitement reproductible, un détail de la fiche peut changer (par exemple le ton). Le groupe, lui, dépend surtout des familles d'aspects.

## Lancement

```powershell
python app.py
```

Puis ouvrir http://127.0.0.1:7860.

## 1. Pendant l'expérience 1 (diapo 6) : onglet « Version ratée contre la nôtre »

- Choisir **Avis 1794** (il est proposé en premier).
- Texte : « Je déconseille pour ce service (retail). rayons mal géré ; stock problématique. Multiples erreurs, aucun suivi… »
- **Version A** (few-shot) : mots relevés `rayons, stock` ; aspects délais et disponibilité, confort et équipement.
- **Version B** (zero-shot) : mots relevés `rayons mal géré, stock problématique, multiples erreurs, aucun suivi, aucune solution proposée, relances` ; aspects délais, service client, communication.
- Demander à la classe laquelle est ratée, puis cliquer sur **« Révéler la réponse »** : c'est la B. Elle a pris les phrases générales pour des problèmes.
- Fonctionne **sans réseau** : ce sont les réponses enregistrées à l'étape 5.

## 2. Pendant la diapo 11 : onglet « Analyser un avis »

Taper chaque texte, puis « Analyser ». Pour chacun, montrer la fiche (colonne de gauche), le groupe et son portrait (droite), et l'étoile « Vous êtes ici » sur la carte.

| Texte à taper | Ce qu'on doit voir |
|---|---|
| `Ma box coupe sans arrêt et le service client ne répond pas.` | télécom ; fiabilité technique, service client ; mots `box, service client` ; agacé, gravité 4. Groupe **Pannes techniques** (155 avis). |
| `J'attends ma livraison depuis trois semaines et personne ne me dit où est mon colis.` | livraison ; délais et disponibilité, communication et information ; agacé, gravité 3. Groupe **Attente sans information** (200 avis). |
| `Super séjour, chambre impeccable et personnel adorable, merci !` | hôtel, gravité 1. Groupe Prestation et confort décevants, **avec l'avertissement « Peu ou pas de mécontentement »**. |
| `bonjour` | « Aucun problème repéré » : les mots inventés par le LLM ne sont pas dans le texte, l'application refuse de classer. |

À dire sur l'avis positif : K-Means range **toujours** un avis dans le groupe le plus proche, même s'il n'y a rien à ranger. Aucun des 1 000 avis du jeu n'a la gravité 1, donc l'application prévient.

Si on a du temps (facultatif) :

| Texte | Groupe obtenu |
|---|---|
| `On m'a facturé deux fois l'abonnement et personne ne veut me rembourser.` | Prix et facturation |
| `Le plombier est venu avec deux jours de retard et la fuite est toujours là.` | Prestation tardive et mal faite |

## 3. Montrer que le modèle hésite (facultatif, sans réseau)

Coller cet avis du jeu (fiche pré-calculée) :

`Décevant pour ce service (banque). virement mal géré ; conseiller problématique ; application décevant. Manque de rigueur et de suivi ; difficile d’avoir une réponse rapide. On se sent abandonné dès qu’un problème survient. La communication est confuse et les délais ne sont pas tenus. Difficile de recommander en l’état.`

Il cite 4 familles (prix, personnel, fiabilité, communication). Il tombe dans **Pannes techniques**, avec le message « **Le modèle hésite** » : il est presque à égale distance de **Prix et facturation**. Environ 1 avis du jeu sur 4 déclenche ce message (seuil 0,85, choisi par nous). Cela illustre la silhouette faible (0,18).

Attention : l'apostrophe de « difficile d’avoir » est typographique (’). Il faut copier le texte depuis ce fichier, sinon la fiche n'est pas reconnue et l'application appelle le LLM.

## Plan de secours sans réseau

Sans réseau (ou sans clé), un texte nouveau donne un message d'erreur clair, sans plantage. Dans ce cas :

1. Cliquer sur **« Avis du jeu au hasard »** puis **« Analyser »** : la fiche est pré-calculée (étape 6), aucun appel au LLM.
2. Coller les 3 avis de l'activité ([activite.md](activite.md)) : ils sont aussi dans le jeu.
3. L'onglet « Version ratée contre la nôtre », la « Cartographie » et les « Expériences » marchent toujours.
4. Dire honnêtement : « sans réseau, on ne peut analyser que les avis déjà extraits ; c'est le rôle du LLM pour un texte nouveau ».
