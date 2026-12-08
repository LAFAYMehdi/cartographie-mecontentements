# Plan de réalisation — Cartographie des mécontentements

Sujet 1 (clustering × sorties structurées), binôme, application Gradio.
Sources : `README.md` (bilan de faisabilité) et `Projet/Projet.md` du dépôt du cours ([davidlaiymani/IA_BUT3](https://github.com/davidlaiymani/IA_BUT3)).

## Contraintes du cours à respecter

- Les deux notions ont un **vrai rôle** : sans le LLM ou sans le clustering, l'application ne fonctionne plus.
- **Une expérience mesurée par notion** (comparaison + métrique adaptée, interprétée).
- Côté génératif : évaluation sur un jeu de cas **annotés à la main**.
- Modèle **entraîné hors de l'application** (script/notebook, puis `joblib.dump`), chargé au démarrage, jamais réentraîné par requête.
- **Aucune clé d'API** dans le code ni le dépôt (`.env` exclu).
- Dépôt GitHub avec README : installation et lancement ; données, source, licence ; rôle de chaque notion et résultats des expériences ; limites.
- Chaque choix (modèle, prétraitement, métrique, prompt, schéma) doit pouvoir être expliqué à l'oral.
- L'esthétique de l'interface n'est pas notée.

## Calendrier

| Date | Jalon |
|---|---|
| Semaine du 30 nov. | Point d'étape : appli qui tourne, deux notions branchées (même partiellement) |
| Lun. 7 déc. | Publication de l'ordre de passage |
| **Dim. 13 déc., 23 h 59** | Remise du dépôt (code + README) |
| Lun. 14 / mar. 15 déc. | Soutenance : 15 min d'exposé + 5 min de questions |

## Arborescence cible

```
app.py                  # application Gradio
src/
  config.py             # lecture du .env
  schema.py             # modèles Pydantic (fiche structurée)
  llm.py                # appel LLM + prompt + few-shot
  features.py           # fiche -> vecteur numérique
scripts/
  01_prepare_data.py    # téléchargement + échantillon
  02_extract.py         # extraction LLM en lot (reprise sur erreur)
  03_eval_extraction.py # expérience générative
  04_train_clustering.py# expérience prédictive + joblib.dump
notebooks/              # exploration, graphiques
data/                   # parquet, annotations, fiches (gros fichiers hors dépôt si besoin)
models/                 # pipeline.joblib, portraits.json
results/                # tableaux et figures des expériences
```

---

## Étape 1 — Mise en place de l'environnement

**Objectif :** un projet qui s'installe et appelle le LLM.

- `requirements.txt` : `gradio`, `pandas`, `pyarrow`, `scikit-learn`, `openai`, `pydantic`, `python-dotenv`, `joblib`, `matplotlib`/`plotly`, `huggingface_hub` ou `datasets`.
- `.env.example` (sans clé) recopié en `.env` ; vérifier que `.env` est bien ignoré.
- `src/config.py` : lit `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`.
- Créer les clés Groq (et Mistral en secours), installer Ollama en solution de repli.
- Test : un appel « bonjour » au LLM réussit.

**Fini quand :** `pip install -r requirements.txt` puis un script de test répond.

## Étape 2 — Données : exploration et échantillon

**Objectif :** un échantillon propre et justifié.

- Télécharger le parquet `BenGaia/avis-clients` (colonnes réelles : `text`, `rating` 1–10).
- Exploration : distribution des notes, des 25 secteurs, longueur des avis, part des avis où le secteur est entre parenthèses (~80 %).
- Filtrer les avis négatifs (`rating <= 5`, ~7 500).
- Tirer un **échantillon stratifié** (secteur × note) de ~1 000 avis, `random_state` fixé → `data/sample.parquet`.
- Lister les ~90 aspects bruts présents pour préparer les familles d'aspects (étape 3).
- Noter les limites : avis synthétiques construits sur gabarits, colonnes différentes de la fiche du jeu.

**Fini quand :** `scripts/01_prepare_data.py` produit l'échantillon et un court notebook d'exploration existe.

## Étape 3 — Schéma de sortie structurée et prompt

**Objectif :** une fiche structurée fiable, au contenu juste et pas seulement au format valide.

- `src/schema.py` (Pydantic) :
  - `secteur` : `Literal`/`Enum` des 25 secteurs ;
  - `aspects` : **liste** (1 à 4) de familles d'aspects parmi une dizaine (ex. prix/facturation, qualité produit, service client/SAV, délai/attente, propreté/hygiène, confort/équipement, personnel/accueil, fiabilité technique, communication/information, sécurité) ;
  - `aspects_bruts` : liste de chaînes (mots tels qu'écrits dans l'avis) ;
  - `ton` : énumération (ex. déçu, agacé, en colère, ironique, neutre) ;
  - `gravite` : entier 1–5 avec une échelle définie précisément ;
  - un `Field(description=...)` sur chaque champ.
- Table de correspondance aspects bruts → familles, construite à partir de l'étape 2 (sert aussi de vérité pour l'annotation).
- `src/llm.py` : appel via le SDK `openai` (compatible Groq/Mistral/Ollama), sortie validée par Pydantic, température 0, nouvelle tentative si JSON invalide.
- Deux versions du prompt : **zero-shot** et **few-shot** (3 à 5 exemples couvrant des secteurs et gravités différents ; ces exemples ne doivent pas faire partie du jeu d'évaluation).

**Fini quand :** un avis donné en entrée renvoie un objet `Fiche` valide, avec les deux modes de prompt.

## Étape 4 — Jeu d'évaluation annoté à la main

**Objectif :** la vérité terrain de l'expérience générative. **À faire par le binôme, pas par le LLM.**

- Tirer ~50 avis (hors échantillon few-shot), variés en secteur et en note, dont des avis sans secteur entre parenthèses.
- Guide d'annotation court (définition de chaque famille d'aspects, de chaque ton, de l'échelle de gravité).
- Annoter séparément à deux sur une partie, puis comparer pour mesurer l'accord et lever les ambiguïtés.
- Sauvegarder dans `data/annotations.csv` (ou `.jsonl`).

**Fini quand :** 50 fiches de référence sont validées par les deux membres.

## Étape 5 — Expérience générative : évaluation de l'extraction

**Objectif :** choisir la configuration d'extraction sur une base mesurée.

- `scripts/04_eval_extraction.py` compare au moins :
  - zero-shot vs few-shot (expérience principale) ;
  - en option : Groq vs Ollama, ou LLM vs regex pour le secteur (base de référence).
- Métriques :
  - exactitude par champ (secteur, ton) ;
  - **indice de Jaccard** moyen sur les familles d'aspects ;
  - gravité : exactitude exacte et à ±1, ou MAE ;
  - taux de JSON valide, temps et coût par avis.
- Résultats en tableau dans `results/`, avec analyse des erreurs typiques (ex. `qualite_produit` partout, gravité incohérente).

**Fini quand :** un tableau de résultats justifie la configuration retenue.

## Étape 6 — Extraction en lot

**Objectif :** ~1 000 fiches structurées pour le clustering.

- `scripts/02_extract.py` avec la configuration retenue :
  - cache/reprise : chaque fiche écrite dès qu'elle est obtenue (`jsonl`), on ne refait pas les avis déjà traités ;
  - respect des quotas (Groq ~1 000 requêtes/jour) : pause et nouvelles tentatives sur erreur 429 ;
  - journal des échecs de validation.
- Résultat : `data/fiches.parquet` (avis + fiche).
- Contrôle rapide : distributions des champs extraits, quelques fiches relues.

**Fini quand :** au moins ~1 000 fiches valides sont disponibles (lancer tôt : cela peut prendre une journée de quota).

## Étape 7 — Clustering et expérience prédictive

**Objectif :** des familles de problèmes interprétables, choisies par une expérience mesurée.

- `src/features.py` : fiche → vecteur :
  - aspects : encodage multi-étiquettes (`MultiLabelBinarizer`) ;
  - ton : one-hot ;
  - gravité : standardisée ;
  - secteur : one-hot, **optionnel** (variable de l'expérience).
- `scripts/04_train_clustering.py` :
  - K-Means pour k = 2 à 12 : **coude** (inertie) et **silhouette** ;
  - comparaison **avec / sans secteur** et/ou **K-Means vs CAH** ;
  - stabilité sur données non vues : entraîner sur 80 %, affecter les 20 % restants, comparer à un clustering refait (ARI), ou silhouette sur le jeu tenu à part ;
  - ACP en 2D pour visualiser les groupes ;
  - `joblib.dump` du `Pipeline` complet (encodage + modèle) dans `models/`.
- Figures et tableaux dans `results/`.

**Fini quand :** le k et la variante retenus sont justifiés, et le modèle est sauvegardé.

## Étape 8 — Portrait de chaque groupe

**Objectif :** rendre chaque cluster lisible pour l'utilisateur.

- Par cluster : effectif, familles d'aspects dominantes, secteurs les plus présents, ton majoritaire, gravité moyenne, note moyenne, 3 avis représentatifs (les plus proches du centre).
- En option : demander au LLM un nom et un résumé du groupe à partir de ces statistiques (encore une sortie structurée), à relire à la main.
- Sauvegarde dans `models/portraits.json`.

**Fini quand :** chaque groupe a un nom compréhensible et un portrait chiffré.

## Étape 9 — Application Gradio

**Objectif :** l'application finale où les deux notions sont indispensables.

- Chargement au démarrage : pipeline `joblib`, portraits, fiches.
- Onglet **Analyser un avis** : texte saisi → fiche structurée (LLM) → cluster prédit (modèle chargé) → portrait du groupe.
- Onglet **Cartographie** : nuage ACP coloré par groupe, portraits, filtres par secteur.
- Onglet **Expériences** : tableaux et graphiques des étapes 5 et 7.
- Gestion des erreurs : clé absente, quota dépassé, sortie invalide (message clair, pas de plantage).
- Pour le point d'étape de cette semaine : une première version qui fait seulement « avis → fiche → cluster » suffit.

**Fini quand :** `python app.py` lance l'application et le parcours complet fonctionne.

## Étape 10 — README final et dépôt

**Objectif :** un dépôt complet pour le 13 décembre.

- Installation et lancement (commandes exactes, `.env.example`).
- Données : source, licence CC BY 4.0, échantillonnage, caractère synthétique.
- Rôle de chaque notion dans l'application.
- Résultats des deux expériences, avec tableaux et interprétation.
- Limites : avis synthétiques, petite taille du jeu annoté, dépendance au LLM, choix de k discutable, coût et quotas.
- Vérification : clone neuf → installation → lancement ; aucune clé dans l'historique Git.

**Fini quand :** un tiers peut relancer le projet à partir du seul README.

## Étape 11 — Soutenance (format « cours »)

**Objectif :** 15 minutes pédagogiques + 5 minutes de questions.

- Déroulé : sujet et application (2 min) → cours sur le **clustering** (intuition, K-Means, choix de k, pièges : échelle des variables, k imposé, formes non convexes) → cours sur les **sorties structurées** (schéma JSON, Pydantic, « format garanti ≠ contenu juste », few-shot) → expériences et résultats → une limite honnête.
- Illustrations en direct dans l'application.
- Faire participer la classe (ex. lui faire classer quelques avis à la main, ou deviner le groupe d'un avis).
- **Les deux membres maîtrisent tout** : la répartition de la parole est tirée au sort. Préparer une liste de questions probables (pourquoi silhouette, pourquoi Jaccard, pourquoi température 0, pourquoi ce k, que se passe-t-il sans le secteur…).
- Répétition chronométrée.

**Fini quand :** support prêt, démo testée hors connexion de secours (fiches pré-calculées), deux répétitions faites.

---

## Dépendances et parallélisation

- 1 → 2 → 3 → 5 → 6 → 7 → 8 → 9 → 10 → 11.
- L'étape 4 (annotation) peut se faire **en parallèle** de l'étape 3, par l'autre membre du binôme.
- Un squelette de l'étape 9 peut commencer dès l'étape 3 (avec un clustering provisoire) pour le point d'étape.
- Lancer l'étape 6 au plus tôt à cause des quotas.
