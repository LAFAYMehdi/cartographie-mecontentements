# Guide d'annotation — étape 4

But : écrire à la main, pour 50 avis, la fiche que le LLM devrait produire. Ces fiches servent de **vérité terrain** à l'étape 5. Elles doivent donc suivre exactement les mêmes définitions que le prompt du LLM : tout ce qui suit est repris de `src/schema.py`.

## Qui remplit quoi

| Fichier | Qui | Avis |
|---|---|---|
| `data/annotation/annotateur_A.csv` | membre A | les 50 avis |
| `data/annotation/annotateur_B.csv` | membre B | 15 avis, aussi présents dans le fichier de A |

Règles :

- **Chacun annote seul.** Ne regardez pas le fichier de l'autre et ne discutez pas des 15 avis communs avant d'avoir lancé la vérification. Sinon l'accord mesuré ne veut plus rien dire.
- **N'utilisez pas de LLM**, même pour « vérifier » : on veut une référence humaine pour juger le LLM.
- Jugez sur le **texte seul**, comme le LLM. La note de l'avis n'est volontairement pas dans le fichier.
- Ne modifiez pas les colonnes `id_source` et `text`, ni l'ordre des lignes.
- N'ouvrez pas `data/annotation/selection.csv` avant d'avoir fini : il contient la note et le secteur de chaque avis.

## Procédure pas à pas

Toutes les commandes se lancent dans PowerShell, à la racine du dépôt.

1. **Récupérer la branche** (une fois) :
   ```powershell
   git fetch origin
   git checkout claude/etape4-annotation-df83f6
   ```
2. **Préparer Python** (une fois, si le dossier `.venv` n'existe pas) :
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   Si l'activation est refusée : `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, puis réessayer. Aux sessions suivantes, seule la ligne `Activate.ps1` est utile.
3. **Lire ce guide en entier**, surtout les règles de décision et les exemples (10 minutes).
4. **Annoter seul** son fichier (A : environ 1 h à 1 h 30 ; B : environ 25 minutes). On peut contrôler son format à tout moment, même à moitié rempli (les lignes vides sont ignorées) :
   ```powershell
   python scripts/03b_verifier_annotations.py
   ```
5. **Envoyer son fichier** quand les deux ont fini. Fermer Excel, puis (B remplace `A` par `B`) :
   ```powershell
   git add data/annotation/annotateur_A.csv
   git commit -m "Annotation A"
   git pull
   git push
   ```
6. **Vérifier et mesurer l'accord** (un seul membre, après avoir récupéré les deux fichiers avec `git pull`) : lancer `python scripts/03b_verifier_annotations.py`, faire corriger les erreurs signalées, noter les chiffres d'accord affichés.
7. **Trancher les désaccords ensemble** : remplir la colonne `valeur_retenue` de `data/annotation/desaccords.csv` (détails à la fin de ce guide).
8. **Produire la référence** : `python scripts/03b_verifier_annotations.py --finaliser`, qui écrit `data/annotations.csv`.

## Format des colonnes

Ouvrez le fichier dans Excel (double-clic). Enregistrez avec **Ctrl+S**, puis répondez « Conserver le format actuel » : le fichier reste un CSV UTF-8 séparé par des `;`. Si vous passez par « Enregistrer sous », choisissez **CSV UTF-8 (délimité par des virgules)** : malgré son nom, Excel en français utilise alors le `;`.

| Colonne | Contenu | Exemple |
|---|---|---|
| `secteur` | 1 secteur parmi les 25 de la liste ci-dessous, écrit à l'identique | `location de voiture` |
| `aspects` | 1 à 4 familles, séparées par `;`, sans doublon | `prix_facturation;demarches_contrat` |
| `aspects_bruts` | aspects recopiés de l'avis, en minuscules, sans le qualificatif, séparés par `;` | `caution;assurance` |
| `ton` | `mitige`, `decu`, `agace` ou `en_colere` | `decu` |
| `gravite` | entier de 1 à 5 | `4` |
| `commentaire` | facultatif : un doute, une hésitation entre deux valeurs | `hésité entre 4 et 5` |

Les espaces autour des `;` sont tolérés. Écrivez les valeurs sans accent ni majuscule quand la liste n'en a pas (`en_colere`, pas `En colère`). Le script de vérification signale toute valeur hors liste.

## Les 25 secteurs

Écrivez le secteur exactement comme dans ce tableau : accents, minuscules, `/` et espaces compris. Ce sont les secteurs écrits entre parenthèses dans les avis du jeu, repris de `src/schema.py`.

| | | | | |
|---|---|---|---|---|
| alimentaire | application mobile | assurance | banque | culture |
| e-commerce | hôtel | immobilier | livraison | location de voiture |
| logiciel/SaaS | loisirs | mode | restaurant | retail |
| réparation | santé | service public | transport | télécom |
| voyage/agence | éducation/formation | électroménager | énergie | événement |

## Les 12 familles d'aspects

| Famille | Définition |
|---|---|
| `prix_facturation` | Montant payé ou réclamé : prix, tarif, frais, facture, devis, caution, honoraires. |
| `qualite_produit` | Caractéristiques d'un **bien matériel** acheté ou consommé : matières, taille, fraîcheur, plats, emballage, état du colis. |
| `qualite_prestation` | Qualité du **travail rendu** par un professionnel : diagnostic, pédagogie, animation, programmation, organisation, voyage vendu. |
| `delai_disponibilite` | Le client n'obtient pas le produit ou le service au moment voulu : délais, attente, retard, rupture de stock, pas de créneau ni de rendez-vous. |
| `service_client` | Aide apportée après un problème, souvent à distance : SAV, support, assistance, service client. |
| `personnel_accueil` | Attitude et conseils du personnel en contact direct : accueil, écoute, conseiller, livreur, service en salle. |
| `demarches_contrat` | Démarches administratives et conditions du contrat : dossier, garantie, retours, réservation, billetterie, assurance d'une location. |
| `communication_information` | Information donnée au client : clarté des explications, signalétique, mode d'emploi, suivi de commande. |
| `fiabilite_technique` | Pannes et dysfonctionnements d'un outil technique : application, plateforme, réseau, débit, box, mises à jour. |
| `confort_equipement` | Confort et état des lieux ou du matériel mis à disposition : chambre, literie, bruit, ambiance, ergonomie, véhicule, rayons. |
| `proprete_hygiene` | Saleté ou manque d'hygiène des lieux, du matériel ou des aliments. |
| `securite` | Risque pour la sécurité des personnes, des biens ou des données. |

La table `data/correspondance_aspects.csv` donne, pour chacun des 94 aspects bruts du jeu, la famille retenue à l'étape 3 (colonne `famille`) et la justification des cas ambigus (colonne `decision`). C'est la **référence par défaut** : consultez-la en cas de doute.

## Les 4 tons

Le ton décrit **comment** le client parle (son émotion), pas la gravité du problème.

| Ton | Quand | Indices typiques |
|---|---|---|
| `mitige` | le client reconnaît du positif | « assez bien », « je reste partagé » |
| `decu` | déception sans emportement | « décevant », « très déçu », « je ne recommande pas » |
| `agace` | exaspération face à des problèmes répétés | « beaucoup de soucis », « à corriger rapidement » |
| `en_colere` | indignation ou rejet | « une honte », « passez votre chemin », « plus jamais » |

## L'échelle de gravité

La gravité décrit **ce qui** est arrivé au client : l'importance du problème.

| Gravité | Signification | Indices typiques |
|---|---|---|
| 1 | gêne mineure, client globalement satisfait | « correct mais pas parfait » |
| 2 | expérience mitigée, l'ensemble reste acceptable | « je reste partagé », « à revoir » |
| 3 | mauvaise expérience, plusieurs problèmes nets, le client ne recommande pas | « je ne recommande pas » |
| 4 | très mauvaise expérience, problèmes graves ou sans solution malgré des relances | « aucune solution malgré plusieurs relances », « je déconseille fortement » |
| 5 | inacceptable : rejet total ou préjudice grave (danger, argent perdu) | « à fuir », « une honte », « plus jamais » |

## Règles de décision pour les cas ambigus

1. **Secteur absent du texte** : déduisez-le des aspects cités (« débit », « box » → télécom). Si deux secteurs restent possibles, choisissez celui où ces aspects sont les plus typiques et notez l'autre dans `commentaire`.
2. **Phrases générales ≠ aspects.** Les phrases comme « Manque de rigueur et de suivi », « La communication est confuse et les délais ne sont pas tenus » ou « Le processus manque de clarté » reviennent dans tous les secteurs. Ce ne sont **pas** des aspects : on ne les met ni dans `aspects` ni dans `aspects_bruts`. Seuls comptent les aspects de la liste « aspect qualificatif ; aspect qualificatif ».
3. **Aspect brut** : recopiez le mot de l'avis sans son qualificatif (`débit`, pas `débit décevant`). Gardez l'ordre du texte.
4. **Famille d'un aspect** : partez de `data/correspondance_aspects.csv`. Changez de famille seulement si le contexte l'impose, et dites-le dans `commentaire`. Exemple connu : `service` au restaurant = service en salle → `personnel_accueil`, alors que la table dit `service_client`.
5. **Bien ou service ?** Ce qu'on achète ou consomme (plat, vêtement, appareil) → `qualite_produit`. Le travail d'un professionnel (diagnostic, cours, animation) → `qualite_prestation`.
6. **Deux aspects dans la même famille** : la famille n'apparaît qu'une fois dans `aspects`, mais les deux aspects restent dans `aspects_bruts`.
7. **Plusieurs indices de gravité** : le niveau le plus élevé l'emporte. « Aucune solution malgré plusieurs relances » (4) suivi de « Plus jamais » (5) → 5.
8. **Ton et gravité sont indépendants** : un client peut être `decu` avec une gravité 4 (voir l'exemple 2).
9. **Vraie hésitation** : choisissez la valeur la plus proche des définitions ci-dessus et écrivez le doute dans `commentaire`. Ne laissez pas de champ vide.

## Exemples (tirés de `data/few_shot.json`)

**Exemple 1** — « Franchement nul pour ce service (restaurant). cuisson mal géré ; service problématique ; ambiance mal géré. Multiples erreurs, aucun suivi et aucune solution proposée malgré plusieurs relances. Plus jamais. »

| secteur | aspects | aspects_bruts | ton | gravite |
|---|---|---|---|---|
| restaurant | qualite_produit;personnel_accueil;confort_equipement | cuisson;service;ambiance | en_colere | 5 |

Pourquoi : « service » au restaurant = service en salle (règle 4) ; « plus jamais » → gravité 5 (règle 7).

**Exemple 2** — « Grosse déception pour ce service (location de voiture). caution mal géré ; assurance problématique. Multiples erreurs, aucun suivi et aucune solution proposée malgré plusieurs relances. Je déconseille fortement. »

| secteur | aspects | aspects_bruts | ton | gravite |
|---|---|---|---|---|
| location de voiture | prix_facturation;demarches_contrat | caution;assurance | decu | 4 |

Pourquoi : déception sans emportement → `decu`, mais problème sans solution → gravité 4 (règle 8).

**Exemple 3** — « Beaucoup de soucis. contenu problématique ; plateforme décevant ; support mal géré ; pédagogie mal géré. À corriger rapidement. »

| secteur | aspects | aspects_bruts | ton | gravite |
|---|---|---|---|---|
| éducation/formation | qualite_prestation;fiabilite_technique;service_client | contenu;plateforme;support;pédagogie | agace | 3 |

Pourquoi : secteur absent, déduit de « pédagogie » et « plateforme » (règle 1) ; contenu et pédagogie = travail rendu → `qualite_prestation`, une seule fois (règles 5 et 6).

## Après l'annotation : vérification et accord

Lancez depuis la racine du dépôt :

```bash
python scripts/03b_verifier_annotations.py
```

Le script :

1. **valide chaque ligne** avec le modèle `Fiche` de `src/schema.py` et affiche les erreurs avec leur numéro de ligne Excel. Corrigez-les dans votre fichier, puis relancez ;
2. **mesure l'accord** entre A et B sur les 15 avis communs ;
3. **écrit les désaccords** dans `data/annotation/desaccords.csv`.

Ensuite, discutez ensemble de chaque désaccord et écrivez la valeur retenue dans la colonne `valeur_retenue` de `desaccords.csv`. Ne modifiez plus les 15 avis communs dans `annotateur_A.csv` ni `annotateur_B.csv` : ils servent à la mesure d'accord. Si la discussion fait apparaître une erreur du même type sur un avis que seul A a annoté, corrigez-la directement dans `annotateur_A.csv`.

Enfin, produisez le fichier de référence :

```bash
python scripts/03b_verifier_annotations.py --finaliser
```

Il part du fichier de A, applique les valeurs retenues, revalide les 50 fiches et écrit `data/annotations.csv`.

### Ce que mesure le kappa de Cohen

Le **pourcentage d'accord** compte la part des avis où A et B ont mis la même valeur. Il a un défaut : une partie de cet accord arrive **par hasard**. Si les deux annotateurs mettent `decu` à 80 % des avis, ils tombent d'accord sur environ 0,8 × 0,8 = 64 % des avis même en répondant au hasard. Un accord de 70 % paraît bon, mais il est à peine meilleur que le hasard.

Le **kappa de Cohen** corrige cela :

κ = (accord observé − accord attendu par hasard) / (1 − accord attendu par hasard)

L'accord attendu par hasard se calcule avec la fréquence de chaque valeur chez chaque annotateur.

- κ = 1 : accord parfait ;
- κ = 0 : pas mieux que le hasard ;
- κ < 0 : moins bien que le hasard.

Lecture habituelle (Landis et Koch, 1977) : < 0,20 faible, 0,21–0,40 passable, 0,41–0,60 modéré, 0,61–0,80 fort, > 0,80 presque parfait.

Pour la **gravité**, le script affiche aussi un kappa **pondéré linéairement** : un écart de 4 contre 5 y compte moins qu'un écart de 1 contre 5, ce qui convient à une échelle ordonnée.

Pour les **familles d'aspects**, chaque annotateur donne un ensemble de familles : on ne peut pas dire simplement « pareil » ou « différent ». On utilise l'**indice de Jaccard** : taille de l'intersection divisée par la taille de l'union. Exemple : A = {prix, délai}, B = {prix, service_client} → 1 famille commune sur 3 distinctes → 0,33. Le script donne la moyenne sur les 15 avis.

Limite : avec 15 avis, le kappa est très instable. Un seul désaccord le fait varier de plusieurs points. Il sert à repérer les champs mal définis, pas à donner une mesure précise.
