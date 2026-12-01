# cartographie-mecontentements

Projet IA BUT3 — **Sujet 1 : Cartographie des mécontentements** (clustering × sorties structurées), interface en **Gradio**.

Le LLM transforme chaque avis client en fiche structurée (secteur, aspects critiqués, ton, gravité). Un clustering regroupe ensuite ces fiches en familles de problèmes, et l'application dresse le portrait de chaque groupe.

## Bilan de faisabilité (vérifié le 19/11/2026)

**Le projet est faisable gratuitement.**

| Élément | Vérification | Résultat |
|---|---|---|
| Données [BenGaia/avis-clients](https://huggingface.co/datasets/BenGaia/avis-clients) | Téléchargées (parquet de 700 Ko), accès libre sans compte | ✅ 15 000 avis, dont 7 500 avec une note ≤ 5, licence **CC BY 4.0** |
| Gradio et bibliothèques | Installés sous Python 3.15 et 3.12, petite appli Gradio lancée | ✅ gradio 6.32, scikit-learn 1.9, openai 3.55, pydantic 2 |
| Mistral / Groq | API joignables (une clé est demandée) | ✅ Clé gratuite sans carte bancaire, non testée avec une vraie clé |
| Ollama (local) | `llama3.1:8b` sur Mac M3 16 Go, sortie structurée testée sur 2 avis | ✅ JSON valide, 5 à 16 s par avis |

### Observations sur les données

- Les colonnes s'appellent `text` et `rating` (de 1 à 10), et non `input`/`output` comme l'annonce la fiche du jeu.
- Les avis sont **synthétiques**, construits à partir de gabarits, ce que la fiche ne mentionne pas. Exemple : *« Décevant pour ce service (télécom). réseau problématique ; débit décevant ; facture problématique ; SAV mal géré. »* C'est une limite à signaler.
- On compte 25 secteurs. Le secteur est écrit entre parenthèses dans environ 80 % des avis ; les 20 % restants (environ 3 000) obligent à le déduire, ce qui donne un vrai rôle au LLM.
- Un avis critique 2 à 4 aspects, et les avis négatifs en citent environ 90 différents (« literie », « débit », « honoraires »…). Le schéma doit donc accepter une **liste** d'aspects, et le LLM doit les ramener à une dizaine de familles communes aux secteurs.

### Observations sur le LLM

- Avec un prompt minimal, `llama3.1:8b` (Ollama) produit un JSON valide, mais un contenu médiocre : il met `qualite_produit` partout et attribue une gravité de 1 à un avis « À fuir ». **Le format est garanti, pas le contenu.** Il faut donc des descriptions dans le schéma et des exemples (few-shot).
- Pour l'extraction principale, utiliser plutôt **Groq** (environ 1 000 requêtes par jour, soit un échantillon de 1 000 avis en une journée) ou **Mistral**. Ollama reste la solution de secours : gratuit et sans limite, mais 1 000 avis prennent 1 h 30 à 3 h.

### Pistes d'expériences

- **Sorties structurées** : comparer zero-shot et few-shot, ou Ollama et Mistral/Groq, ou le LLM et une regex pour le secteur, sur environ 50 avis annotés à la main (exactitude par champ, indice de Jaccard sur les aspects).
- **Clustering** : comparer plusieurs valeurs de k, ou K-Means et CAH, ou les variables avec et sans le secteur (silhouette, coude, lecture des groupes).

## Configuration

Créer un fichier `.env`, déjà exclu par le `.gitignore`, à ne jamais committer :

```bash
LLM_BASE_URL=https://api.mistral.ai/v1
LLM_API_KEY=votre-clé
LLM_MODEL=mistral-small-latest
```

## Données

[BenGaia/avis-clients](https://huggingface.co/datasets/BenGaia/avis-clients), Hugging Face, licence CC BY 4.0.

`python scripts/01_prepare_data.py` télécharge la conversion Parquet du jeu (révision figée), puis écrit :

- `data/avis_clients.parquet` : le jeu complet (15 000 avis, ~700 Ko, committé pour travailler hors connexion) ;
- `data/sample.parquet` : 1 000 avis négatifs (`rating <= 5`), échantillon stratifié secteur × note, `random_state = 42` ;
- `data/aspects_bruts.csv` : les 94 aspects bruts des avis négatifs et leur fréquence.

`data/correspondance_aspects.csv` propose, à la main, une famille pour chaque aspect brut (11 familles, lignes ambiguës signalées). L'exploration est dans `notebooks/01_exploration.ipynb`, les figures dans `results/etape2_*.png`.

**Limites des données.** Les avis sont synthétiques : chacun suit un gabarit (une ouverture, 2 à 4 aspects suivis d'un qualificatif parmi 5, puis des phrases génériques), avec exactement 1 500 avis par note. Le vocabulaire est donc pauvre (94 aspects), le secteur est écrit entre parenthèses dans 80 % des avis et se devine presque toujours par les aspects dans le reste. Le jeu sert à démontrer la méthode, pas à mesurer la robustesse du LLM sur de vrais avis. La fiche du jeu annonce des colonnes `input`/`output` alors que le fichier contient `text` et `rating`, et le dépôt ne fournit qu'un JSONL (on utilise la conversion Parquet automatique de Hugging Face). Enfin, la note 5 contient des avis mitigés, voire plutôt positifs (« Globalement satisfaisant »).
