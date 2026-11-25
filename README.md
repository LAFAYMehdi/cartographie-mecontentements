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
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=votre-clé
LLM_MODEL=openai/gpt-oss-20b
```

## Données

[BenGaia/avis-clients](https://huggingface.co/datasets/BenGaia/avis-clients), Hugging Face, licence CC BY 4.0.
