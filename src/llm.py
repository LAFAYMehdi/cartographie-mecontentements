"""Appel au LLM : transforme le texte d'un avis en `Fiche` validée par Pydantic.

Fonction principale : `extraire_fiche(texte, mode)`, avec deux modes de prompt :
- "zero_shot" : consignes + schéma, sans exemple ;
- "few_shot"  : mêmes consignes + 5 avis déjà annotés (data/few_shot.json).
L'étape 5 comparera ces deux modes sur le jeu annoté à la main.

On passe par le SDK `openai` car Mistral, Groq et Ollama exposent tous une API
compatible OpenAI : changer de fournisseur revient à changer LLM_BASE_URL et
LLM_MODEL dans le fichier .env, sans toucher au code.
"""
import json
import time
from pathlib import Path

from openai import OpenAI, RateLimitError
from pydantic import ValidationError

from src.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, exiger_cle
from src.schema import ECHELLE_GRAVITE, FAMILLES, Fiche

# Nombre maximal d'appels pour un même avis. Au-delà, on abandonne plutôt que
# de boucler indéfiniment (et de consommer le quota gratuit).
NB_TENTATIVES = 3

# max_retries : le SDK réessaie tout seul (avec une attente croissante) en cas
# d'erreur réseau ou de limite de débit (HTTP 429), fréquente avec les offres gratuites.
# La bibliothèque refuse une clé vide dès la création du client : on met une valeur
# factice, jamais envoyée puisque exiger_cle() arrête tout avant le premier appel.
client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY or "absente", max_retries=5)

CHEMIN_EXEMPLES = Path(__file__).resolve().parent.parent / "data" / "few_shot.json"
EXEMPLES = json.loads(CHEMIN_EXEMPLES.read_text(encoding="utf-8"))
# Garde-fou : un exemple mal annoté apprendrait une erreur au LLM. On vérifie
# donc que chaque fiche d'exemple respecte le schéma dès le chargement.
for exemple in EXEMPLES:
    Fiche.model_validate(exemple["fiche"])


def construire_prompt_systeme() -> str:
    """Rédige les consignes communes aux deux modes : rôle, familles, gravité, schéma JSON.

    Le schéma JSON de `Fiche` contient les descriptions de chaque champ
    (`Field(description=...)`) : c'est ainsi que le LLM apprend le sens attendu
    de chaque valeur, et pas seulement le format.
    """
    familles = "\n".join(f"- {nom} : {definition}" for nom, definition in FAMILLES.items())
    schema = json.dumps(Fiche.model_json_schema(), ensure_ascii=False, indent=2)
    return f"""Tu analyses des avis clients négatifs ou mitigés, rédigés en français.
Pour chaque avis, tu remplis une fiche structurée.

Familles d'aspects autorisées (choisis la famille dont la définition correspond le mieux à chaque aspect cité) :
{familles}

Échelle de gravité :
{ECHELLE_GRAVITE}

Réponds UNIQUEMENT par un objet JSON conforme à ce schéma, sans texte autour :
{schema}"""


PROMPT_SYSTEME = construire_prompt_systeme()


def construire_messages(texte: str, mode: str) -> list[dict]:
    """Assemble la liste de messages envoyée au LLM pour un avis.

    En few-shot, chaque exemple devient un échange « avis de l'utilisateur ->
    fiche JSON de l'assistant ». Le LLM imite ensuite ce format de réponse et
    ces choix (ex. « service » au restaurant -> personnel_accueil).
    """
    messages = [{"role": "system", "content": PROMPT_SYSTEME}]
    if mode == "few_shot":
        for exemple in EXEMPLES:
            messages.append({"role": "user", "content": exemple["texte"]})
            messages.append(
                {"role": "assistant", "content": json.dumps(exemple["fiche"], ensure_ascii=False)}
            )
    messages.append({"role": "user", "content": texte})
    return messages


def extraire_fiche(texte: str, mode: str = "zero_shot", journal: dict | None = None) -> Fiche:
    """Envoie un avis au LLM et renvoie la fiche validée.

    Si la réponse n'est pas un JSON valide ou ne respecte pas le schéma
    (secteur inventé, gravité 7…), on renvoie au LLM sa réponse et le message
    d'erreur de Pydantic, puis on redemande, jusqu'à NB_TENTATIVES appels.
    Lève une RuntimeError si aucune tentative ne réussit.

    `journal` (facultatif, utilisé par l'évaluation de l'étape 5) : si on passe
    un dictionnaire, la fonction y écrit le nombre d'appels faits (« tentatives »)
    et les jetons consommés (« jetons_entree », « jetons_sortie »), cumulés sur
    toutes les tentatives, car chaque nouvel essai est payé aussi.
    """
    if mode not in ("zero_shot", "few_shot"):
        raise ValueError(f"mode inconnu : {mode!r} (attendu : 'zero_shot' ou 'few_shot')")

    exiger_cle()
    messages = construire_messages(texte, mode)
    if journal is None:
        journal = {}  # personne ne lira ces chiffres, mais le code reste le même
    journal.update(tentatives=0, jetons_entree=0, jetons_sortie=0)
    for tentative in range(1, NB_TENTATIVES + 1):
        reponse = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            # Température 0 : le modèle choisit toujours le mot le plus probable.
            # Les résultats sont ainsi (presque) reproductibles, ce qu'il faut pour
            # une extraction et pour comparer équitablement zero-shot et few-shot.
            temperature=0,
            # Sortie structurée : le fournisseur contraint la réponse à suivre le
            # schéma JSON de Fiche (mêmes clés, mêmes valeurs autorisées).
            # Le simple mode {"type": "json_object"} ne suffisait pas : testé avec
            # Mistral, le modèle recopiait la structure du schéma
            # ({"description": ..., "properties": {...}}) au lieu de remplir la fiche.
            # Pydantic revérifie quand même tout juste après (bornes, nombre d'aspects…),
            # car tous les fournisseurs n'appliquent pas ces contraintes.
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "Fiche", "schema": Fiche.model_json_schema(), "strict": True},
            },
        )
        journal["tentatives"] = tentative
        # `usage` : jetons comptés par le fournisseur (absent chez certains, d'où le test).
        if reponse.usage is not None:
            journal["jetons_entree"] += reponse.usage.prompt_tokens
            journal["jetons_sortie"] += reponse.usage.completion_tokens
        contenu = reponse.choices[0].message.content
        try:
            return Fiche.model_validate_json(contenu)
        except ValidationError as erreur:
            print(f"Tentative {tentative}/{NB_TENTATIVES} : fiche invalide, nouvel essai.")
            # On montre l'erreur au LLM : corriger une réponse précise marche mieux
            # que relancer la même question à température 0 (qui redonnerait la même réponse).
            messages = messages + [
                {"role": "assistant", "content": contenu},
                {"role": "user", "content": f"Ta réponse ne respecte pas le schéma :\n{erreur}\nRenvoie le JSON corrigé."},
            ]
    raise RuntimeError(f"Aucune fiche valide après {NB_TENTATIVES} tentatives pour l'avis : {texte[:80]}…")


# ---------------------------------------------------------------------------
# Appel « robuste » : quotas et chronométrage (écrit à l'étape 5, partagé avec l'étape 6)
# ---------------------------------------------------------------------------

# Pause entre deux appels. 1,5 s à l'étape 5 par prudence ; mise à 0 pendant l'étape 6 :
# notre offre Mistral payante accepte ce débit, et une erreur 429 éventuelle reste
# gérée plus bas (attente puis nouvel essai), donc la pause n'est pas indispensable.
PAUSE_ENTRE_APPELS_S = 0
# Le SDK openai réessaie déjà seul sur une erreur 429 (max_retries=5, voir `client` plus haut),
# mais avec des attentes courtes. Si le quota reste dépassé, on attend plus longtemps ici.
ATTENTE_APRES_429_S = 30
NB_ESSAIS_APRES_429 = 3


class QuotaDepasse(Exception):
    """Le quota reste dépassé malgré les attentes : ce n'est pas un échec du modèle.

    Exception à part (et non RuntimeError) pour que l'extraction en lot puisse la
    distinguer d'une fiche invalide : on ne note pas l'avis comme raté, on attend.
    """


def appeler_llm(texte: str, mode: str) -> dict:
    """Extrait une fiche et renvoie tout ce qu'on veut mesurer : fiche, durée, tentatives, jetons.

    Une erreur 429 (quota dépassé) n'est pas une erreur du modèle : on attend et on
    recommence. Un échec de validation après 3 tentatives (RuntimeError levée par extraire_fiche),
    lui, est une vraie erreur du modèle : on l'enregistre avec fiche = None.
    """
    for essai in range(1, NB_ESSAIS_APRES_429 + 1):
        journal = {}
        debut = time.perf_counter()
        try:
            fiche = extraire_fiche(texte, mode=mode, journal=journal).model_dump()
            erreur = None
        except RateLimitError:
            print(f"  Quota dépassé (429), attente de {ATTENTE_APRES_429_S} s (essai {essai}/{NB_ESSAIS_APRES_429})")
            time.sleep(ATTENTE_APRES_429_S)
            continue
        except RuntimeError as exception:
            fiche, erreur = None, str(exception)
        # Durée de l'appel complet, nouvelles tentatives comprises : c'est ce que
        # coûte vraiment chaque avis lors de l'extraction en lot de l'étape 6.
        duree = time.perf_counter() - debut
        return {"fiche": fiche, "erreur": erreur, "duree_s": round(duree, 3), **journal}
    raise QuotaDepasse("Quota toujours dépassé : relancer le script plus tard (le cache garde ce qui est fait).")
