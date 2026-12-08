"""Application Gradio : cartographie des mécontentements (étape 9).

Les deux notions du projet y sont indispensables :
- la sortie structurée du LLM transforme un avis libre en `Fiche` ;
- le clustering (modèle entraîné à l'étape 7) range cette fiche dans un groupe.

Le modèle, les portraits et les fiches sont chargés une fois au démarrage ; rien
n'est réentraîné pendant l'utilisation. Sans clé d'API, l'application démarre
quand même : les avis du jeu ont une fiche pré-calculée (étape 6).

Lancement depuis la racine du dépôt :
    python app.py
"""
import json
import unicodedata
from pathlib import Path

import gradio as gr
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

RACINE = Path(__file__).resolve().parent
DATA = RACINE / "data"
MODELES = RACINE / "models"
RESULTATS = RACINE / "results"
TOUS = "Tous les secteurs"
LIBELLES_TON = {"mitige": "mitigé", "decu": "déçu", "agace": "agacé", "en_colere": "en colère"}


LIBELLES_FAMILLE = {
    "prix_facturation": "prix et facturation",
    "qualite_produit": "qualité du produit",
    "qualite_prestation": "qualité de la prestation",
    "delai_disponibilite": "délais et disponibilité",
    "service_client": "service client",
    "personnel_accueil": "personnel et accueil",
    "demarches_contrat": "démarches et contrat",
    "communication_information": "communication et information",
    "fiabilite_technique": "fiabilité technique",
    "confort_equipement": "confort et équipement",
    "proprete_hygiene": "propreté et hygiène",
    "securite": "sécurité",
}


def libelle(famille: str) -> str:
    return LIBELLES_FAMILLE[famille]


# ---------------------------------------------------------------------------
# Chargement unique au démarrage
# ---------------------------------------------------------------------------
PIPELINE = joblib.load(MODELES / "pipeline.joblib")
PORTRAITS = {p["groupe"]: p for p in json.loads((MODELES / "portraits.json").read_text(encoding="utf-8"))}
FICHES = pd.read_parquet(DATA / "fiches_groupes.parquet")
FICHES_CONNUES = {ligne.text.strip(): ligne for ligne in FICHES.itertuples()}

# Projection 2D des fiches, pour le dessin seulement (le modèle n'en dépend pas).
ACP = PCA(n_components=2, random_state=42)
_points = ACP.fit_transform(PIPELINE.named_steps["vecteur"].transform(FICHES))
POINTS = _points + np.random.default_rng(42).normal(0, 0.03, _points.shape)


# ---------------------------------------------------------------------------
# Onglet « Analyser un avis »
# ---------------------------------------------------------------------------
def obtenir_fiche(texte: str) -> tuple[dict, str]:
    """Renvoie (fiche, origine). Lève gr.Error avec un message clair si le LLM est indisponible."""
    connue = FICHES_CONNUES.get(texte)
    if connue is not None:
        fiche = {
            "secteur": connue.secteur,
            "aspects": list(connue.aspects),
            "aspects_bruts": list(connue.aspects_bruts),
            "ton": connue.ton,
            "gravite": int(connue.gravite),
        }
        return fiche, "fiche pré-calculée à l'étape 6 (avis du jeu, aucun appel au LLM)"

    # Import ici : l'application démarre et affiche la cartographie sans client LLM.
    from openai import APIConnectionError, APIError, AuthenticationError, RateLimitError

    from src.config import LLM_MODEL, CleManquante
    from src.llm import extraire_fiche

    try:
        fiche = extraire_fiche(texte, mode="few_shot").model_dump()
    except CleManquante as erreur:
        raise gr.Error(f"{erreur} Sans clé, utilisez le bouton « Avis du jeu au hasard ».") from None
    except AuthenticationError:
        raise gr.Error("Clé d'API refusée : vérifiez LLM_API_KEY dans le fichier .env.") from None
    except RateLimitError:
        raise gr.Error("Quota du LLM dépassé : réessayez dans quelques minutes.") from None
    except APIConnectionError:
        raise gr.Error("Impossible de joindre le LLM : vérifiez la connexion Internet.") from None
    except APIError as erreur:
        raise gr.Error(f"Erreur du fournisseur du LLM : {erreur}") from erreur
    except RuntimeError as erreur:
        raise gr.Error("Le LLM n'a pas produit de fiche valide pour ce texte.") from erreur
    return fiche, f"extraite à l'instant par {LLM_MODEL}"


def normaliser(texte: str) -> str:
    """Minuscules, sans accents ni apostrophe typographique, pour comparer des mots."""
    texte = texte.lower().replace("’", "'")
    return unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode()


def fiche_fondee(fiche: dict, texte: str) -> bool:
    """Vrai si au moins un des mots relevés par le LLM figure bien dans le texte.

    Le schéma impose au moins un aspect : devant « bonjour », le LLM est obligé d'en
    inventer (il recopie ses exemples). Ce contrôle l'écarte. Sur les 1 000 avis du
    jeu, tous les mots relevés figurent dans le texte.
    """
    return any(normaliser(mot) in normaliser(texte) for mot in fiche["aspects_bruts"])


def texte_fiche(fiche: dict, origine: str) -> str:
    return "\n".join([
        "### 1. Fiche structurée",
        f"*{origine}*",
        "",
        f"- **Secteur** : {fiche['secteur']}",
        f"- **Aspects** : {', '.join(libelle(a) for a in fiche['aspects'])}",
        f"- **Mots de l'avis** : {', '.join(fiche['aspects_bruts'])}",
        f"- **Ton** : {LIBELLES_TON[fiche['ton']]}",
        f"- **Gravité** : {fiche['gravite']} / 5",
    ])


def texte_portrait(p: dict) -> str:
    def parts(liste, traduire=lambda v: v):
        return ", ".join(f"{traduire(x['valeur'])} {x['part']:.0%}" for x in liste)

    lignes = [
        f"**{p['nom']}** — {p['effectif']} avis",
        "",
        p["resume"],
        "",
        f"- **Aspects** : {parts(p['familles'], libelle)}",
        f"- **Secteurs** : {parts(p['secteurs'])}",
        f"- **Tons** : {parts(p['tons'], LIBELLES_TON.get)}",
        f"- **Gravité moyenne** : {p['gravite_moyenne']} / 5 — **note moyenne** : {p['note_moyenne']} / 10",
        "",
        "**Avis représentatifs**",
    ]
    lignes += [f"> {e['texte']}\n" for e in p["exemples"]]
    return "\n".join(lignes)


# Un avis « hésite » si son centre le plus proche n'est pas nettement plus près que le
# suivant : rapport des distances d'au moins 0,85, soit environ 1 avis du jeu sur 4.
SEUIL_HESITATION = 0.85


def hesitation(vecteur: np.ndarray, groupe: int) -> str:
    """Message à afficher quand l'avis est presque aussi proche d'un deuxième groupe."""
    distances = PIPELINE.named_steps["modele"].transform(vecteur)[0]
    second = int(np.argsort(distances)[1])
    if distances[groupe] < SEUIL_HESITATION * distances[second]:
        return ""
    return (f"> ⚠️ **Le modèle hésite** : cet avis est presque aussi proche du groupe "
            f"**{PORTRAITS[second]['nom']}**.\n\n")


def situer(vecteur: np.ndarray):
    """Le nuage des 1 000 avis, avec une étoile à la place de l'avis analysé."""
    figure = carte(TOUS)
    axe = figure.axes[0]
    x, y = ACP.transform(vecteur)[0]
    axe.scatter(x, y, marker="*", s=550, color="gold", edgecolor="black", linewidth=1.2, zorder=5)
    axe.annotate("Vous êtes ici", (x, y), xytext=(0, 16), textcoords="offset points", ha="center",
                 fontsize=11, fontweight="bold", zorder=6,
                 bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "black"})
    axe.set_title("Où se place cet avis parmi les 1 000 autres ?")
    return figure


def analyser(texte: str):
    texte = (texte or "").strip()
    if not texte:
        raise gr.Error("Saisissez d'abord un avis.")
    fiche, origine = obtenir_fiche(texte)
    if not fiche_fondee(fiche, texte):
        message = ("### Aucun problème repéré\n"
                   "Les mots relevés par le LLM ne figurent pas dans ce texte : il n'y a rien à classer. "
                   "Saisissez un avis qui dit ce qui s'est mal passé.")
        return message, "", gr.Plot(visible=False)
    vecteur = PIPELINE.named_steps["vecteur"].transform(pd.DataFrame([fiche]))
    groupe = int(PIPELINE.named_steps["modele"].predict(vecteur)[0])
    alerte = ""
    if fiche["gravite"] == 1:
        # Aucun des 1 000 avis du jeu n'a la gravité 1 : le modèle n'a jamais vu ce cas.
        alerte = ("> ⚠️ **Peu ou pas de mécontentement** : le groupe ci-dessous est seulement le plus "
                  "proche, tous les groupes contiennent des avis négatifs.\n\n")
    portrait = "### 2. Groupe prédit\n" + alerte + hesitation(vecteur, groupe) + texte_portrait(PORTRAITS[groupe])
    return texte_fiche(fiche, origine), portrait, gr.Plot(situer(vecteur), visible=True)


def avis_au_hasard() -> str:
    return FICHES["text"].sample(1).iloc[0]


# ---------------------------------------------------------------------------
# Onglet « Cartographie »
# ---------------------------------------------------------------------------
def chaleur():
    """Tableau coloré : part des avis de chaque groupe qui citent chaque famille d'aspects."""
    familles = list(LIBELLES_FAMILLE)
    parts = np.array([
        [FICHES.loc[FICHES["groupe"] == g, "aspects"].map(lambda a, f=f: f in a).mean() for f in familles]
        for g in PORTRAITS
    ])
    figure, axe = plt.subplots(figsize=(10, 5))
    # Une seule teinte, de clair (rare) à foncé (fréquent) : la couleur code une quantité.
    axe.imshow(parts, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (ligne, colonne), part in np.ndenumerate(parts):
        axe.text(colonne, ligne, f"{part * 100:.0f}", ha="center", va="center", fontsize=9,
                 color="white" if part > 0.55 else "#222222")
    axe.set_xticks(range(len(familles)), [libelle(f) for f in familles], rotation=40, ha="right")
    axe.set_yticks(range(len(PORTRAITS)), [p["nom"] for p in PORTRAITS.values()])
    axe.tick_params(length=0)
    axe.spines[:].set_visible(False)
    axe.set_title("De quoi se plaint-on dans chaque groupe ? (% des avis du groupe)")
    figure.tight_layout()
    plt.close(figure)
    return figure


def barres(secteur: str):
    """Nombre d'avis par groupe pour le secteur choisi (barres triées, la plus longue en haut)."""
    fiches = FICHES if secteur == TOUS else FICHES[FICHES["secteur"] == secteur]
    comptes = fiches["groupe"].value_counts().reindex(list(PORTRAITS), fill_value=0).sort_values()
    figure, axe = plt.subplots(figsize=(10, 3.8))
    dessin = axe.barh([PORTRAITS[g]["nom"] for g in comptes.index], comptes.values,
                      height=0.65, color="#2a78d6")
    axe.bar_label(dessin, labels=[f"{n} ({n / len(fiches):.0%})" for n in comptes.values],
                  padding=4, fontsize=9)
    axe.set_xlim(0, comptes.max() * 1.18)
    axe.set_xticks([])
    axe.tick_params(length=0)
    axe.spines[["top", "right", "bottom"]].set_visible(False)
    axe.set_title(f"Types de problèmes — {secteur} ({len(fiches)} avis)")
    figure.tight_layout()
    plt.close(figure)
    return figure


def carte(secteur: str):
    choisis = np.ones(len(FICHES), bool) if secteur == TOUS else (FICHES["secteur"] == secteur).to_numpy()
    figure, axe = plt.subplots(figsize=(9, 6))
    axe.scatter(*POINTS[~choisis].T, s=10, color="lightgrey", alpha=0.4)
    for numero, p in PORTRAITS.items():
        masque = choisis & (FICHES["groupe"] == numero).to_numpy()
        axe.scatter(*POINTS[masque].T, s=14, alpha=0.7, color=f"C{numero}",
                    label=f"{p['nom']} ({masque.sum()})")
    axe.set_title(f"Les avis en 2D (ACP) — {secteur}")
    axe.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=9, frameon=False)
    axe.set_xticks([])
    axe.set_yticks([])
    figure.tight_layout()
    plt.close(figure)  # Gradio affiche l'objet ; on évite d'accumuler les figures en mémoire
    return figure


# ---------------------------------------------------------------------------
# Onglet « Version ratée contre la nôtre »
# Rien n'est simulé : ce sont les réponses enregistrées à l'étape 5 et la variante
# de clustering écartée à l'étape 7. Aucun appel au LLM, donc utilisable hors ligne.
# ---------------------------------------------------------------------------
REPONSES = {}
for _ligne in (DATA / "etape5_reponses_llm.jsonl").read_text(encoding="utf-8").splitlines():
    _reponse = json.loads(_ligne)
    REPONSES[(_reponse["mode"], _reponse["id_source"])] = _reponse["fiche"]
REFERENCES = pd.read_csv(DATA / "annotations.csv", sep=";", encoding="utf-8-sig").set_index("id_source")
# Exemples où la différence se voit bien, proposés en premier.
EXEMPLES_PARLANTS = [1794, 14620, 2910, 1249, 13718]
CHOIX_AVIS = EXEMPLES_PARLANTS + [i for i in REFERENCES.index if i not in EXEMPLES_PARLANTS]


def cote_a_cote(identifiant: int) -> tuple[bool, list[str]]:
    """Renvoie (zero_shot_a_gauche, [mode de A, mode de B]). L'ordre change d'un avis à
    l'autre pour que la classe ne devine pas la bonne réponse à sa place."""
    gauche = identifiant % 4 < 2
    return gauche, ["zero_shot", "few_shot"] if gauche else ["few_shot", "zero_shot"]


def colonne(titre: str, fiche: dict) -> str:
    return "\n".join([
        f"### {titre}",
        f"- **Mots relevés** : {', '.join(fiche['aspects_bruts'])}",
        f"- **Aspects** : {', '.join(libelle(a) for a in fiche['aspects'])}",
        f"- **Ton** : {LIBELLES_TON[fiche['ton']]}",
        f"- **Gravité** : {fiche['gravite']} / 5",
    ])


def montrer(identifiant: int):
    _, modes = cote_a_cote(identifiant)
    a, b = (colonne(f"Version {lettre}", REPONSES[(mode, identifiant)]) for lettre, mode in zip("AB", modes))
    return f"> {REFERENCES.loc[identifiant, 'text']}", a, b, ""


def reveler(identifiant: int) -> str:
    gauche, _ = cote_a_cote(identifiant)
    ratee = "A" if gauche else "B"
    attendus = ", ".join(libelle(a) for a in REFERENCES.loc[identifiant, "aspects"].split(";"))
    return (f"**La version ratée est la {ratee}** : le LLM n'a reçu aucun exemple (zero-shot). "
            f"L'autre en a reçu 5 (few-shot).\n\n**Aspects attendus** (référence) : {attendus}.\n\n"
            "Sur les 50 avis, la version sans exemples prend des phrases générales (« manque de suivi ») "
            "pour des problèmes dans 32 avis, contre 4 avec exemples.")


def tons_par_groupe():
    """Le clustering écarté (avec le ton) à côté du nôtre : quel ton dans quel groupe ?"""
    rate = pd.read_csv(RESULTATS / "etape7_avec_ton.csv", sep=";", index_col="groupe")
    notre = pd.crosstab(FICHES["groupe"], FICHES["ton"])
    notre.index = [PORTRAITS[g]["nom"] for g in notre.index]
    rate.index = [f"Groupe {g + 1}" for g in rate.index]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for axe, tableau, titre in zip(axes, (rate, notre), ("Version ratée : avec le ton", "La nôtre : aspects seuls")):
        tableau = tableau[list(LIBELLES_TON)]
        parts = tableau.div(tableau.sum(axis=1), axis=0).to_numpy()
        axe.imshow(parts, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for (i, j), part in np.ndenumerate(parts):
            axe.text(j, i, f"{part * 100:.0f}", ha="center", va="center", fontsize=9,
                     color="white" if part > 0.55 else "#222222")
        axe.set_xticks(range(len(LIBELLES_TON)), list(LIBELLES_TON.values()))
        axe.set_yticks(range(len(tableau)), tableau.index)
        axe.tick_params(length=0)
        axe.spines[:].set_visible(False)
        axe.set_title(titre)
    figure.suptitle("Part de chaque ton dans chaque groupe (%)")
    figure.tight_layout()
    plt.close(figure)
    return figure


# ---------------------------------------------------------------------------
# Onglet « Expériences »
# ---------------------------------------------------------------------------
MESURES_EXTRACTION = {
    "secteur_exactitude": "Secteur juste",
    "secteur_exactitude_avec_parentheses": "Secteur juste, écrit dans l'avis",
    "secteur_exactitude_sans_parentheses": "Secteur juste, à deviner",
    "ton_exactitude": "Ton juste",
    "gravite_exactitude": "Gravité exacte",
    "gravite_exactitude_a_1_pres": "Gravité à un niveau près",
    "gravite_ecart_absolu_moyen": "Gravité : écart moyen (niveaux)",
    "gravite_biais_moyen": "Gravité : biais (positif = surestime)",
    "familles_jaccard": "Aspects : indice de Jaccard",
    "familles_precision": "Aspects : précision",
    "familles_rappel": "Aspects : rappel",
    "familles_identiques": "Aspects : liste exactement juste",
    "aspects_bruts_jaccard": "Mots de l'avis : indice de Jaccard",
    "json_valide_du_premier_coup": "JSON valide du premier coup",
    "temps_moyen_par_avis_s": "Temps par avis (s)",
    "jetons_entree_moyens_par_avis": "Jetons d'entrée par avis",
    "jetons_sortie_moyens_par_avis": "Jetons de sortie par avis",
}

AIDE_EXTRACTION = """**Lire le tableau** — les proportions vont de 0 à 1.
**Jaccard** : éléments communs divisés par tous les éléments cités (1 = listes identiques).
**Précision** : part des aspects trouvés qui sont justes. **Rappel** : part des aspects attendus qui sont trouvés."""

AIDE_CLUSTERING = """**Retenu : K-Means, sans secteur, aspects seuls.**
**Silhouette** (de -1 à 1) : un avis est-il plus près de son groupe que du voisin ? La colonne « tenue à part »
la mesure sur 20 % d'avis qui n'ont pas servi à l'apprentissage.
**Stabilité (ARI)** : les groupes se retrouvent-ils sur d'autres avis ? (1 = oui, 0 = hasard).
**NMI** (de 0 à 1) : à quel point le groupe se devine à partir du secteur ou du ton.
La silhouette n'est pas comparable entre des variantes qui n'ont pas les mêmes colonnes."""


def tableau_extraction() -> pd.DataFrame:
    resultats = pd.read_csv(RESULTATS / "etape5_comparaison.csv", sep=";")
    resultats = resultats[resultats["metrique"].isin(MESURES_EXTRACTION)]
    resultats = resultats.assign(metrique=resultats["metrique"].map(MESURES_EXTRACTION))
    resultats = resultats.rename(columns={"metrique": "Mesure", "zero_shot": "Zero-shot",
                                          "few_shot": "Few-shot", "regex": "Regex"})
    return resultats.astype(object).fillna("—").astype(str)


def tableau_clustering() -> pd.DataFrame:
    resultats = pd.read_csv(RESULTATS / "etape7_comparaison.csv", sep=";")
    resultats = resultats[resultats["k"] == 6].drop(columns=["k", "inertie"])
    return resultats.rename(columns={
        "algo": "Algorithme", "secteur": "Secteur", "variables": "Variables", "silhouette": "Silhouette",
        "silhouette_tenue": "Silhouette (tenue à part)", "stabilite_ari": "Stabilité (ARI)",
        "nmi_secteur": "NMI secteur", "nmi_ton": "NMI ton", "plus_petit_groupe": "Plus petit groupe"})


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
with gr.Blocks(title="Cartographie des mécontentements") as demo:
    gr.Markdown("# Cartographie des mécontentements")

    with gr.Tab("Analyser un avis"):
        saisie = gr.Textbox(label="Avis client", lines=4,
                            placeholder="Ex. : Ma box coupe sans arrêt et le service client ne répond pas.")
        with gr.Row():
            bouton = gr.Button("Analyser", variant="primary")
            hasard = gr.Button("Avis du jeu au hasard")
        with gr.Row():
            with gr.Column(scale=1, min_width=360):
                sortie_fiche = gr.Markdown()
                # Sous la fiche, pour être visible sans faire défiler tout le portrait.
                sortie_position = gr.Plot(show_label=False, visible=False)
            with gr.Column(scale=1, min_width=360):
                sortie_groupe = gr.Markdown()
        bouton.click(analyser, saisie, [sortie_fiche, sortie_groupe, sortie_position])
        hasard.click(avis_au_hasard, None, saisie)

    with gr.Tab("Cartographie"):
        gr.Plot(chaleur(), show_label=False)
        filtre = gr.Dropdown([TOUS] + sorted(FICHES["secteur"].unique()), value=TOUS, label="Secteur")
        histogramme = gr.Plot(show_label=False)
        graphique = gr.Plot(show_label=False)
        filtre.change(barres, filtre, histogramme)
        filtre.change(carte, filtre, graphique)
        demo.load(barres, filtre, histogramme)
        demo.load(carte, filtre, graphique)
        for p in PORTRAITS.values():
            with gr.Accordion(f"{p['nom']} ({p['effectif']} avis)", open=False):
                gr.Markdown(texte_portrait(p))

    with gr.Tab("Version ratée contre la nôtre"):
        gr.Markdown("## 1. Le même avis, deux façons de guider le LLM\nLaquelle est la bonne, et pourquoi ?")
        choix = gr.Dropdown([(f"Avis {i}", int(i)) for i in CHOIX_AVIS], value=int(CHOIX_AVIS[0]), label="Avis")
        avis = gr.Markdown()
        with gr.Row():
            version_a = gr.Markdown()
            version_b = gr.Markdown()
        bouton_reponse = gr.Button("Révéler la réponse", variant="primary")
        reponse = gr.Markdown()
        sorties = [avis, version_a, version_b, reponse]
        choix.change(montrer, choix, sorties)
        demo.load(montrer, choix, sorties)
        bouton_reponse.click(reveler, choix, reponse)

        gr.Markdown("## 2. Deux clusterings des mêmes 1 000 avis\nÀ votre avis, que représentent les 4 groupes de gauche ?")
        gr.Plot(tons_par_groupe(), show_label=False)
        with gr.Accordion("La réponse", open=False):
            gr.Markdown(
                "Les 4 groupes de gauche sont **exactement les 4 tons**. Leurs scores sont meilleurs "
                "(silhouette 0,20, stabilité 0,92) que les nôtres à 6 groupes (0,18 et 0,46), mais ils "
                "n'apprennent rien : on connaissait déjà le ton. **Un bon score ne suffit pas.**"
            )

    with gr.Tab("Expériences"):
        gr.Markdown("## Extraction : zero-shot, few-shot, regex (50 avis annotés)")
        gr.Markdown(AIDE_EXTRACTION)
        gr.Dataframe(tableau_extraction())
        gr.Image(str(RESULTATS / "etape5_comparaison.png"), show_label=False)
        gr.Markdown("## Clustering : variantes à 6 groupes")
        gr.Markdown(AIDE_CLUSTERING)
        gr.Dataframe(tableau_clustering())
        gr.Image(str(RESULTATS / "etape7_choix_k.png"), show_label=False)


if __name__ == "__main__":
    demo.launch()
