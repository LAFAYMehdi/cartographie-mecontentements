# Étape 3 — Schéma de sortie structurée et prompt

## Objectif

Transformer le texte d'un avis client en une **fiche structurée** fiable : secteur, familles d'aspects critiqués, aspects bruts, ton et gravité. « Fiable » veut dire deux choses :

1. le **format** est toujours correct (un JSON qui respecte le schéma) ;
2. le **contenu** est juste (la bonne famille, une gravité cohérente avec le texte).

Le README rappelle pourquoi le point 2 compte : avec un prompt minimal, le LLM produisait un JSON valide mais mettait `qualite_produit` partout et donnait une gravité de 1 à un avis « À fuir ». Le format était garanti, pas le contenu.

## Fichiers créés ou modifiés

| Fichier | Rôle |
|---|---|
| `data/correspondance_aspects.csv` | Table « aspect brut → famille » : nouvelle colonne `famille` (choix final) et colonne `decision` (justification). L'ancienne colonne `famille_proposee` est gardée pour l'historique et pour le notebook de l'étape 2. |
| `src/schema.py` | Modèle Pydantic `Fiche`, listes des 25 secteurs, des 12 familles (avec définitions), des 4 tons et échelle de gravité. |
| `src/llm.py` | Fonction `extraire_fiche(texte, mode)` : construit le prompt, appelle le LLM, valide la réponse, réessaie si besoin. |
| `data/few_shot.json` | Les 5 avis annotés à la main utilisés en mode few-shot, avec la raison du choix de chacun. |
| `scripts/02a_demo_extraction.py` | Démonstration : 3 avis de l'échantillon, extraits dans les deux modes. |

## Fonctionnement pas à pas

1. **Chargement** (`src/llm.py`) : on lit `data/few_shot.json` et on valide chaque fiche d'exemple avec `Fiche`. Un exemple mal annoté apprendrait une erreur au LLM ; ce contrôle l'empêche.
2. **Prompt système** (`construire_prompt_systeme`) : rôle du modèle, liste des 12 familles avec leur définition, échelle de gravité, puis schéma JSON de `Fiche`. Ce schéma contient les `Field(description=...)` : c'est ainsi que le LLM apprend le sens de chaque champ.
3. **Messages** (`construire_messages`) :
   - en **zero-shot** : prompt système puis l'avis ;
   - en **few-shot** : prompt système, puis 5 paires « avis (utilisateur) → fiche JSON (assistant) », puis l'avis à traiter. Le LLM imite les réponses précédentes.
4. **Appel** : `client.chat.completions.create(...)` avec `temperature=0` et `response_format` de type `json_schema` : le fournisseur contraint la réponse à suivre le schéma.
5. **Validation** : `Fiche.model_validate_json(contenu)`. Si Pydantic refuse la réponse, on renvoie au LLM sa réponse et le message d'erreur, et on redemande (3 appels au maximum). Après 3 échecs, `RuntimeError`.

## Choix et justifications

### Les 12 familles d'aspects

Point de départ : 94 aspects bruts et 11 familles proposées à l'étape 2. Deux problèmes : `qualite_produit` regroupait environ 25 aspects très différents (des plats comme un diagnostic médical), et 14 aspects étaient marqués ambigus.

Décisions (validées avant de coder le schéma) :

- **Découpage de `qualite_produit`** en deux :
  - `qualite_produit` (15 aspects) : un **bien matériel** acheté ou consommé (matières, taille, fraîcheur, plats, emballage…) ;
  - `qualite_prestation` (10 aspects) : le **travail rendu** par un professionnel (diagnostic, pédagogie, animation, programmation, voyage vendu…).
  
  C'est la distinction bien / service, facile à expliquer et à appliquer.
- **`delai_attente` devient `delai_disponibilite`** et récupère `stock`, `créneau`, `prise de rendez-vous`, `horaires`. Définition commune : *le client n'obtient pas le produit ou le service au moment voulu*. On a préféré fusionner plutôt que créer une 13ᵉ famille `disponibilite` de 4 aspects, qui aurait été difficile à distinguer du délai.
- On garde `proprete_hygiene` (2 aspects) et `securite` (1 aspect) malgré leur petite taille : ce sont des problèmes de nature très différente des autres, souvent graves, qu'on veut voir apparaître dans la carte.

Familles finales (nombre d'aspects bruts / occurrences dans les avis négatifs) :

| Famille | Aspects | Occurrences | Définition |
|---|---|---|---|
| `qualite_produit` | 15 | 3 074 | Caractéristiques d'un bien matériel acheté ou consommé. |
| `delai_disponibilite` | 10 | 2 834 | Le client n'obtient pas le produit ou le service au moment voulu. |
| `confort_equipement` | 13 | 2 543 | Confort et état des lieux ou du matériel mis à disposition. |
| `prix_facturation` | 9 | 2 386 | Montant payé ou réclamé. |
| `qualite_prestation` | 10 | 2 368 | Qualité du travail rendu par un professionnel. |
| `service_client` | 5 | 2 057 | Aide apportée après un problème, souvent à distance. |
| `fiabilite_technique` | 11 | 1 998 | Pannes et dysfonctionnements d'un outil technique. |
| `personnel_accueil` | 6 | 1 951 | Attitude et conseils du personnel en contact direct. |
| `demarches_contrat` | 7 | 1 602 | Démarches administratives et conditions du contrat. |
| `communication_information` | 5 | 1 049 | Information donnée au client. |
| `securite` | 1 | 396 | Risque pour la sécurité des personnes, des biens ou des données. |
| `proprete_hygiene` | 2 | 275 | Saleté ou manque d'hygiène. |

Les 14 aspects ambigus ont tous été tranchés ; la règle suivie est « que reproche le client le plus souvent dans ce secteur ? ». Exemples (toutes les décisions sont dans la colonne `decision` du CSV) :

- `service` → `service_client` (sens majoritaire en assurance et e-commerce). Au restaurant, c'est le service en salle : le LLM peut choisir `personnel_accueil`, et un exemple few-shot le lui montre.
- `virement` (banque) → `delai_disponibilite` : la plainte typique est un virement lent, pas une panne.
- `horaires` → `delai_disponibilite` : ce sont des horaires d'ouverture, pas un défaut d'information.
- `rayons` (retail) → `confort_equipement` : aménagement du magasin.

Le CSV ne donne qu'**une** famille par aspect, alors que le sens dépend parfois du secteur. C'est voulu : le CSV sert de référence par défaut pour l'annotation de l'étape 4, et le LLM, lui, lit le contexte.

### Le ton : 4 valeurs

`mitige`, `decu`, `agace`, `en_colere`. Le ton décrit **comment** le client parle ; la gravité décrit **ce qui** lui est arrivé.

- Chaque valeur est reliée à des formules réelles des gabarits (« je reste partagé », « décevant », « beaucoup de soucis », « une honte »…), pour qu'un annotateur humain puisse trancher.
- Pas de valeur `ironique` : aucun gabarit du jeu n'est ironique, la classe resterait vide et on ne pourrait pas l'évaluer.
- Pas de valeur `neutre` : un avis négatif n'est jamais neutre ; les avis nuancés (note 5) vont dans `mitige`.

### L'échelle de gravité (1 à 5)

| Gravité | Signification | Indice dans le texte |
|---|---|---|
| 1 | Gêne mineure, globalement satisfait | « correct mais pas parfait » |
| 2 | Expérience mitigée, acceptable | « je reste partagé », « à revoir » |
| 3 | Mauvaise expérience | « je ne recommande pas » |
| 4 | Très mauvaise, sans solution | « aucune solution malgré plusieurs relances », « je déconseille fortement » |
| 5 | Inacceptable | « à fuir », « une honte », « plus jamais », ou préjudice grave décrit |

Chaque niveau est ancré sur une formule observable, pour que deux personnes donnent la même note au même avis. Le texte de l'échelle est écrit une seule fois (`ECHELLE_GRAVITE` dans `src/schema.py`) et réutilisé dans la description du champ et dans le prompt.

### Les prompts

- **Descriptions de champs** : elles sont envoyées au LLM dans le schéma. Chacune lève une ambiguïté observée (`qualite_produit` réservé aux biens matériels, aspects bruts sans le qualificatif, secteur à déduire s'il n'est pas écrit…).
- **Température 0** : le modèle prend toujours le mot le plus probable. Les résultats sont (presque) reproductibles, ce qu'il faut pour une extraction et pour comparer les deux modes à l'étape 5.
- **Sortie structurée `json_schema`** plutôt que le simple mode JSON : testé avec Mistral, le mode `json_object` renvoyait un JSON valide… qui recopiait la structure du schéma (`{"description": ..., "properties": {...}}`) au lieu de remplir la fiche. Pydantic revérifie tout derrière, car tous les fournisseurs n'appliquent pas les bornes (1 à 4 aspects, gravité de 1 à 5).
- **Nouvelle tentative avec l'erreur** : à température 0, reposer la même question donne la même réponse. On montre donc au LLM sa réponse et l'erreur de Pydantic pour qu'il la corrige.
- **Few-shot : 5 exemples** tirés de `data/avis_clients.parquet`, **hors** `data/sample.parquet` (le script de démo le vérifie), pour qu'ils ne se retrouvent pas dans le jeu d'évaluation. Ils couvrent les 4 tons, les gravités 2 à 5, 5 secteurs différents, 2 avis sans secteur écrit, et les pièges connus (`service` au restaurant, `pédagogie` en prestation, `stock` et `virement` en disponibilité).

## Résultats du test

`python scripts/02a_demo_extraction.py` avec `mistral-small-latest` (6 appels, aucune nouvelle tentative nécessaire) :

| Avis | Mode | Secteur | Familles | Ton | Gravité |
|---|---|---|---|---|---|
| 3 — télécom, « Décevant… Je ne recommande pas » (note 3) | zero-shot | télécom | fiabilité, prix, service client, communication | en_colere | 5 |
| | few-shot | télécom | fiabilité, prix, service client | decu | 4 |
| 41 — sans secteur, « sécurité ; application… Je reste partagé » (note 5) | zero-shot | application mobile | fiabilité, sécurité | mitige | 2 |
| | few-shot | logiciel/SaaS | sécurité, fiabilité | mitige | 2 |
| 125 — sans secteur, « prise de rendez-vous ; hygiène ; diagnostic » (note 5) | zero-shot | santé | délai/disponibilité, propreté, prestation | mitige | 2 |
| | few-shot | santé | démarches/contrat, propreté, prestation | mitige | 2 |

Ce qu'on observe :

- Le format est toujours valide : 6 fiches sur 6 du premier coup.
- Le few-shot corrige le défaut principal du zero-shot sur l'avis 3 : le zero-shot surestime (en colère, gravité 5) et ajoute des « aspects » tirés des phrases génériques (« rigueur », « suivi »). Le few-shot donne `decu` et ne garde que les 4 vrais aspects. Sa gravité (4) reste un cran au-dessus de notre échelle (3 pour « je ne recommande pas »).
- L'avis 41 est faux dans les deux modes : dans ce jeu, `application` n'apparaît que dans le secteur **banque**, et `sécurité` dans banque et loisirs. Le LLM ne peut pas le savoir sans connaître les gabarits.
- Sur l'avis 125, le few-shot classe `prise de rendez-vous` dans `demarches_contrat`, alors que notre table dit `delai_disponibilite` : le few-shot n'améliore pas tout.

Trois avis ne suffisent pas à conclure : la comparaison chiffrée est l'objet des étapes 4 et 5.

## Limites

- **Un seul fournisseur testé** (Mistral). Groq et Ollama sont compatibles avec le SDK `openai`, mais leur prise en charge de `response_format` de type `json_schema` dépend du modèle choisi. Si un modèle le refuse, Pydantic et la nouvelle tentative restent le filet de sécurité.
- **Une famille par aspect dans le CSV**, alors que le sens dépend parfois du secteur (`service`, `organisation`).
- **Pas de contrôle des doublons** dans `aspects` : le schéma ne l'interdit pas, il le demande seulement dans la description.
- **Avis synthétiques** : ton et gravité suivent surtout la phrase d'ouverture du gabarit, et les notes 1 et 2 utilisent les mêmes formules. On ne peut donc pas distinguer finement les gravités 4 et 5.
- **Coût** : le few-shot envoie 5 exemples à chaque appel, donc chaque appel coûte plus de jetons (et de temps) que le zero-shot.

## Comment relancer

Depuis la racine du projet, avec l'environnement virtuel activé et un fichier `.env` rempli (voir `.env.example`) :

```bash
python scripts/02a_demo_extraction.py
```

Pour extraire un avis depuis Python :

```python
from src.llm import extraire_fiche

fiche = extraire_fiche("Une honte pour ce service (banque). frais mal géré. Plus jamais.", mode="few_shot")
print(fiche.gravite, fiche.aspects)
```

Pour changer de fournisseur, modifier `LLM_BASE_URL`, `LLM_MODEL` et `LLM_API_KEY` dans `.env`.
