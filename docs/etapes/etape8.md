# Étape 8 — Portrait de chaque groupe

## Objectif

Rendre les 6 groupes de l'étape 7 lisibles : un numéro ne dit rien à l'utilisateur, un nom et quelques chiffres oui.

## Fichiers créés

| Fichier | Rôle |
|---|---|
| `scripts/06_portraits.py` | Calcule les statistiques de chaque groupe et choisit les exemples. N'appelle pas le LLM. |
| `models/portraits.json` | Les 6 portraits, chargés par l'application au démarrage. |

## Contenu d'un portrait

Nom, résumé, effectif, 4 familles d'aspects les plus fréquentes, 5 secteurs les plus présents, répartition des tons, gravité moyenne, note moyenne et 3 avis représentatifs.

Les **avis représentatifs** sont les plus proches du centre du groupe (la « moyenne » calculée par K-Means). Beaucoup de fiches ont exactement le même vecteur : on impose donc un secteur différent pour chacun des trois, sinon ils se ressembleraient trop. À distance égale, on prend le plus petit identifiant, pour que le résultat soit reproductible.

## Les 6 groupes

| Groupe | Nom | Avis | Familles dominantes | Secteurs en tête | Gravité |
|---|---|---|---|---|---|
| 0 | Prix et facturation | 191 | prix 97 %, service client 58 % | banque, énergie, logiciel | 3,6 |
| 1 | Prestation et confort décevants | 174 | prestation 83 %, confort 48 % | hôtel, événement, culture | 3,6 |
| 2 | Attente sans information | 200 | délais 88 %, communication 75 % | service public, livraison, transport | 3,8 |
| 3 | Pannes techniques | 155 | fiabilité 99 %, communication 56 % | application mobile, électroménager, télécom | 3,6 |
| 4 | Produit de mauvaise qualité | 160 | produit 99 %, démarches 34 % | alimentaire, mode, location de voiture | 3,7 |
| 5 | Prestation tardive et mal faite | 120 | délais 100 %, prestation 100 % | réparation, loisirs, santé | 3,8 |

## Comment les noms ont été choisis

Les noms et résumés sont rédigés à partir des familles dominantes, puis comparés aux avis représentatifs. Ils sont écrits dans le script (`NOMS`) et non générés par le LLM : 6 noms se relisent facilement, et l'application affiche toujours les mêmes.

Si le modèle est réentraîné, la numérotation des groupes peut changer. Le script vérifie donc que chaque groupe a bien les familles dominantes attendues par son nom, et s'arrête sinon.

## Ce qu'on observe

- **Les groupes traversent les secteurs** : le premier secteur d'un groupe ne dépasse pas 24 % de ses avis. On a bien des types de problèmes, pas des secteurs.
- **Le ton et la gravité sont proches partout** (3,6 à 3,8) : ils n'ont pas servi au clustering, et un type de problème n'est pas plus mal vécu qu'un autre dans ce jeu.

## Limites

- Un nom **simplifie** : dans le groupe 1, 17 % des avis ne citent pas la qualité de la prestation.
- Les groupes 2 et 5 parlent tous les deux de délais ; la différence est ce qui accompagne le délai (manque d'information ou travail mal fait).
- Les 3 exemples sont proches du centre : ils montrent le cas typique, pas la variété du groupe.

## Comment relancer

Après l'étape 7, depuis la racine du dépôt :

```powershell
python scripts/06_portraits.py
```

## À retenir pour l'oral

- Le clustering donne des **numéros**, c'est à nous de donner du **sens** aux groupes.
- Exemples représentatifs = avis les plus proches du centre.
- Les noms sont rédigés et vérifiés à partir des chiffres, avec un garde-fou si le modèle change.
