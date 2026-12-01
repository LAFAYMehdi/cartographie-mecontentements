"""Lecture de la configuration LLM depuis le fichier .env."""
import os

from dotenv import load_dotenv

load_dotenv()

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.mistral.ai/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "mistral-small-latest")
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()

if not LLM_API_KEY:
    raise RuntimeError(
        "LLM_API_KEY manquante : copiez .env.example en .env et renseignez votre clé Mistral."
    )
