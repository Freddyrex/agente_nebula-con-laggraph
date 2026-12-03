"""Configuración por nodo (R11). Solo modelos abiertos vía Ollama."""

from __future__ import annotations

import os
from copy import deepcopy

ROUTER_MODEL = os.getenv("ROUTER_MODEL", "qwen3.5:0.8b")
GEN_MODEL = os.getenv("GEN_MODEL", "qwen2.5-coder:1.5b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "embeddinggemma:latest")

# Memoria conversacional: ventana de mensajes (3 turnos usuario/asistente).
MAX_HISTORY_MESSAGES = 6
MAX_RETRIES = 2

NODE_CONFIGS: dict[str, dict] = {
    "route": {
        "model": ROUTER_MODEL,
        "temperature": 0.0,  # determinista: clasificación de ruta estable
        "top_p": 0.9,
        "top_k": 20,
        "justification": "Clasificación determinista de intención/hallazgo.",
    },
    "extract_entities": {
        "model": ROUTER_MODEL,
        "temperature": 0.0,  # determinista: extracción estructurada sin variación
        "top_p": 0.9,
        "top_k": 20,
        "justification": "Extracción estructurada de entidades y señales.",
    },
    "draft": {
        "model": GEN_MODEL,
        "temperature": 0.5,  # equilibrada: respuesta útil con variación controlada
        "top_p": 0.9,
        "top_k": 40,
        "justification": "Generación equilibrada de recomendación explicable.",
    },
    "check": {
        "model": ROUTER_MODEL,
        "temperature": 0.0,  # determinista: verificación/juez consistente
        "top_p": 0.9,
        "top_k": 20,
        "justification": "Juez/verificación determinista antes de finalizar.",
    },
}

def get_node_config(node: str, draft_params: dict | None = None) -> dict:
    cfg = deepcopy(NODE_CONFIGS[node])
    if node == "draft" and draft_params:
        cfg.update(draft_params)
    return cfg
