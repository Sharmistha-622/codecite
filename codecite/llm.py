"""One small wrapper around any OpenAI-compatible endpoint (OpenRouter, Groq,
OpenAI, a local Ollama server...)."""
from __future__ import annotations

import json
import os
import re

from openai import OpenAI

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
                         api_key=os.environ["LLM_API_KEY"])
    return _client


def chat(system: str, user: str, temperature: float = 0.0) -> str:
    r = client().chat.completions.create(
        model=os.getenv("LLM_MODEL", "meta-llama/llama-3.3-70b-instruct:free"),
        temperature=temperature,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return r.choices[0].message.content or ""


def chat_json(system: str, user: str) -> dict:
    raw = chat(system + "\nRespond with a single JSON object and nothing else.", user)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}
