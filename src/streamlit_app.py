"""Local web interface for the NEBULA/SMAC agent."""

import logging

import streamlit as st

from src.graph import app
from src.memory import ConversationMemory


def show_answer(turn: dict, show_trace: bool) -> None:
    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        if show_trace:
            with st.expander("Traza del agente"):
                st.text(f"Ruta: {turn['route']}")
                st.text(" → ".join(turn["trace"]))
                st.text(f"Llamadas LLM: {turn['llm_calls']} · Reintentos: {turn['retries']}")


st.set_page_config(page_title="NEBULA / SMAC", page_icon="💬")
st.title("NEBULA / SMAC")
st.caption("Consulta la documentación, revisa un ticket o registra un incidente sintético.")

if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory()
    st.session_state.turns = []

with st.sidebar:
    show_trace = st.toggle("Mostrar traza del agente", value=True)
    if st.button("Nueva conversación"):
        st.session_state.memory.clear()
        st.session_state.turns.clear()

scenario_example = st.button("Consultar el último corte de la simulación DFL")
example = st.button("Consultar la latencia del benchmark SMAC")
for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.text(turn["question"])
    show_answer(turn, show_trace)

question = st.chat_input("Escribe una pregunta sobre NEBULA")
if scenario_example:
    question = "Cuéntame cómo sigue la simulación"
elif example:
    question = "¿Cuál fue la latencia p95 registrada en el benchmark SMAC de NEBULA con 200 iteraciones?"

if question and question.strip():
    question = question.strip()
    with st.chat_message("user"):
        st.text(question)
    try:
        with st.spinner("Consultando al agente local…"):
            state = app.invoke(
                {"user_input": question, "history": st.session_state.memory.load()}
            )
    except Exception:
        logging.getLogger(__name__).exception("NEBULA agent invocation failed")
        st.error("La consulta falló. Revisa que Ollama esté activo y que los modelos estén instalados.")
    else:
        st.session_state.memory.set_messages(state["history"])
        turn = {
            "question": question,
            "answer": state["final_answer"],
            "route": state["route"],
            "trace": state["trace"],
            "llm_calls": state["llm_calls"],
            "retries": state.get("retries", 0),
        }
        st.session_state.turns.append(turn)
        show_answer(turn, show_trace)
