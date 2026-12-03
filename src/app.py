"""CLI (R13)."""

from __future__ import annotations

import os

from .graph import build_app
from .memory import ConversationMemory


def main() -> None:
    app = build_app()
    memory = ConversationMemory()
    show_trace = os.getenv("AGENT_TRACE", "0") == "1"
    print("Agente NEBULA/SMAC (LangGraph). Comandos: /salir, /reset, /trace")
    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        command = user_input.lower()
        if command == "/salir":
            break
        if command == "/reset":
            memory.clear()
            print("Historial borrado.")
            continue
        if command == "/trace":
            show_trace = not show_trace
            print(f"Traza {'activada' if show_trace else 'desactivada'}.")
            continue
        state = app.invoke(
            {
                "user_input": user_input,
                "history": memory.load(),
                "retries": 0,
                "llm_calls": 0,
                "trace": [],
            }
        )
        memory.set_messages(state.get("history", []))
        if show_trace:
            print(
                f"[ruta={state.get('route')} nodos={state.get('trace')} "
                f"llamadas_llm={state.get('llm_calls')} reintentos={state.get('retries')}]"
            )
        print(state.get("final_answer", ""))


if __name__ == "__main__":
    main()
