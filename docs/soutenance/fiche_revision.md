# Fiche de révision (une page)

**Le projet en une phrase.** Un LLM transforme un avis client en fiche (secteur, familles d'aspects, ton, gravité), puis K-Means range la fiche dans une des 6 familles de problèmes.

**Données.** BenGaia/avis-clients, CC BY 4.0. 15 000 avis notés de 1 à 10, 25 secteurs. 7 500 négatifs (note ≤ 5). Échantillon stratifié secteur × note : 1 000 avis, `random_state = 42`. Avis **synthétiques** (gabarits).

## Notion 1 — sortie structurée

| Idée | À savoir dire |
|---|---|
| Intuition | Un formulaire à cases au lieu d'une rédaction. |
| Principe | Classe Pydantic `Fiche` → schéma JSON → `response_format = json_schema` → Pydantic revérifie → si refus, on renvoie l'erreur (3 essais). |
| Réglages | `mistral-small-latest`, température 0, few-shot (5 exemples hors jeu d'évaluation). |
| Piège | Format garanti ≠ contenu juste : 100 % de JSON valides, mais le zero-shot prend des phrases générales pour des aspects (32 avis sur 50, contre 4). |
| Reproductibilité | Température 0 ≠ déterministe : 45 fiches sur 50 identiques entre deux exécutions. |

**Expérience 1 (50 avis annotés)** — zero-shot / few-shot / regex

| Mesure | zero | few | regex |
|---|---|---|---|
| Secteur non écrit (10 avis) | 0,90 | 0,90 | **0,00** |
| Ton | 0,64 | 0,72 | — |
| Gravité exacte / à ±1 | 0,62 / 0,92 | 0,70 / 1,00 | — |
| Familles (Jaccard) | 0,55 | **0,73** | — |
| Mots de l'avis (Jaccard) | 0,56 | **0,97** | — |

Jaccard = communs / distincts. 1 avis = 2 points : ton et gravité sont des tendances ; l'écart solide est sur les aspects. Coût du few-shot : +34 % de jetons d'entrée.

**Accord humain (15 avis).** Kappa (accord corrigé du hasard) : secteur 0,71, ton 0,73, gravité 0,53. Jaccard familles 0,41. A pré-rempli par règles puis relu ; B à la main.

## Notion 2 — clustering

| Idée | À savoir dire |
|---|---|
| Intuition | Des billes et des assiettes : chaque bille va à l'assiette la plus proche, l'assiette va au milieu de ses billes, on recommence. |
| Vecteur | 12 colonnes 0/1, une par famille d'aspects. Pas de ton, pas de secteur. |
| Silhouette | De −1 à 1 : plus près de son groupe que du voisin ? |
| Stabilité (ARI) | Apprendre sur 80 %, comparer sur 20 % : 1 = mêmes groupes, 0 = hasard. |
| Pièges | Échelle des variables ; k imposé ; groupes ronds seulement. |

**Expérience 2** — 12 variantes, k de 2 à 12

| k = 6, aspects seuls | Silhouette | ARI | NMI secteur |
|---|---|---|---|
| **K-Means sans secteur** | **0,18** | **0,46** | 0,39 |
| CAH sans secteur | 0,13 | 0,31 | 0,37 |
| K-Means avec secteur | 0,14 | 0,47 | 0,49 |

- **Piège du ton** : avec le ton, 4 groupes = les 4 tons (NMI = 1), scores excellents, aucune information. Bon score ≠ groupes utiles.
- **k = 6** : pas de coude net, maximum de stabilité. Silhouette sur avis tenus à part : 0,17.
- **6 groupes** : Attente sans information 200, Prix et facturation 191, Prestation et confort décevants 174, Produit de mauvaise qualité 160, Pannes techniques 155, Prestation tardive et mal faite 120.

## Application et limites

- Modèle entraîné hors de l'appli, `joblib.dump`, chargé au démarrage. Clé dans `.env` (ignoré par Git).
- Sans réseau : bouton « Avis du jeu au hasard » (fiches pré-calculées).
- Avis positif : rangé quand même (K-Means range toujours), avec un avertissement si gravité 1.
- « Le modèle hésite » : rapport des distances ≥ 0,85, environ 25 % des avis.
- **Limites** : avis synthétiques ; référence A pré-remplie par règles ; 50 avis seulement ; groupes peu séparés (0,18) et moyennement stables (0,46).
