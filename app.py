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

    # Import ici et non en haut : src/config.py refuse de se charger sans clé d'API.
    try:
        from openai import APIConnectionError, APIError, AuthenticationError, RateLimitError

        from src.config import LLM_MODEL
        from src.llm import extraire_fiche
    except RuntimeError as erreur:
        raise gr.Error(f"{erreur} Sans clé, utilisez le bouton « Avis du jeu au hasard ».")

    try:
        fiche = extraire_fiche(texte, mode="few_shot").model_dump()
    except AuthenticationError:
        raise gr.Error("Clé d'API refusée : vérifiez LLM_API_KEY dans le fichier .env.")
    except RateLimitError:
        raise gr.Error("Quota du LLM dépassé : réessayez dans quelques minutes.")
    except APIConnectionError:
        raise gr.Error("Impossible de joindre le LLM : vérifiez la connexion Internet.")
    except APIError as erreur:
        raise gr.Error(f"Erreur du fournisseur du LLM : {erreur}")
    except RuntimeError:
        raise gr.Error("Le LLM n'a pas produit de fiche valide pour ce texte.")
    return fiche, f"extraite à l'instant par {LLM_MODEL}"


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
    vecteur = PIPELINE.named_steps["vecteur"].transform(pd.DataFrame([fiche]))
    groupe = int(PIPELINE.named_steps["modele"].predict(vecteur)[0])
    portrait = "### 2. Groupe prédit\n" + hesitation(vecteur, groupe) + texte_portrait(PORTRAITS[groupe])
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
        [FICHES.loc[FICHES["groupe"] == g, "aspects"].map(lambda a: f in a).mean() for f in familles]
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
# Onglet « Expériences »
# ---------------------------------------------------------------------------
def tableau_extraction() -> pd.DataFrame:
    return pd.read_csv(RESULTATS / "etape5_comparaison.csv", sep=";").astype(object).fillna("—").astype(str)


def tableau_clustering() -> pd.DataFrame:
    resultats = pd.read_csv(RESULTATS / "etape7_comparaison.csv", sep=";")
    return resultats[resultats["k"] == 6].drop(columns=["k", "inertie"])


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

    with gr.Tab("Expériences"):
        gr.Markdown("## Extraction : zero-shot, few-shot, regex (50 avis annotés)")
        gr.Dataframe(tableau_extraction())
        gr.Image(str(RESULTATS / "etape5_comparaison.png"), show_label=False)
        gr.Markdown(
            "## Clustering : variantes à 6 groupes\n"
            "Retenu : K-Means, sans secteur, aspects seuls. La silhouette n'est pas comparable "
            "entre des variantes qui n'ont pas les mêmes colonnes."
        )
        gr.Dataframe(tableau_clustering())
        gr.Image(str(RESULTATS / "etape7_choix_k.png"), show_label=False)


if __name__ == "__main__":
    demo.launch()
