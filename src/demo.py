"""Demo no interactiva para el video y la defensa oral (R13).

Ejecuta un caso por ruta principal e imprime la traza del grafo, la ruta
elegida, el número de llamadas al modelo y la respuesta final.
"""

from __future__ import annotations

import argparse
import time

from .graph import build_app

CASES = {
    "faq": "¿Qué hace el agregador Krum en NEBULA?",
    "ticket": "Dame el estado del ticket TCK-0002",
    "escalate": "Hay un ataque byzantino urgente y los nodos no responden",
    "clarify": "Revisa esto",
}


def run_case(app, name: str, text: str) -> None:
    print("=" * 78)
    print(f"CASO {name}: {text}")
    start = time.time()
    state = app.invoke(
        {
            "user_input": text,
            "history": [],
            "retries": 0,
            "llm_calls": 0,
            "trace": [],
        }
    )
    elapsed = time.time() - start
    print(f"ruta      : {state.get('route')} ({state.get('route_reason')})")
    print(f"nodos     : {' -> '.join(state.get('trace', []))}")
    print(f"llamadas  : {state.get('llm_calls')} | reintentos: {state.get('retries')}")
    print(f"latencia  : {elapsed:.2f} s")
    print(f"respuesta : {state.get('final_answer')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo del agente NEBULA/SMAC")
    parser.add_argument(
        "case",
        nargs="?",
        choices=[*CASES, "all"],
        default="all",
        help="Caso a ejecutar (por defecto: all)",
    )
    args = parser.parse_args()
    app = build_app()
    names = list(CASES) if args.case == "all" else [args.case]
    for name in names:
        run_case(app, name, CASES[name])


if __name__ == "__main__":
    main()
