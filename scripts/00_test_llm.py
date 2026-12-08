"""Test de connexion au LLM : un appel « bonjour » via le SDK openai."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI

from src.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, exiger_cle

exiger_cle()
client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
reponse = client.chat.completions.create(
    model=LLM_MODEL,
    messages=[{"role": "user", "content": "Dis bonjour en une phrase."}],
)
print(f"Modèle : {LLM_MODEL}")
print(reponse.choices[0].message.content)
