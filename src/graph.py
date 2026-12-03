"""Grafo LangGraph (R6, R7, R12)."""

from __future__ import annotations

import re
from typing import TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from .chains import (
    answer_chain,
    context_chain,
    judge_chain,
    make_answer_chain,
    make_router_chain,
    route_chain,
    route_from_decision,
)
from .config import MAX_RETRIES
from .memory import trim_history
from .prompts import ROUTER_PROMPT_FEWSHOT
from .schemas import JudgeVerdict, RouteDecision
from .tools import SCENARIO_ID, create_escalation, lookup_ticket, read_dfl_snapshot, read_smac_benchmark


class AgentState(TypedDict, total=False):
    user_input: str
    history: list[BaseMessage]  # memoria conversacional (R6), ventana de 6 mensajes
    route: str
    route_reason: str
    document_query: str
    context: dict
    ticket_info: str
    draft: str
    check_passed: bool
    check_reason: str
    retries: int  # máximo 2
    final_answer: str
    llm_calls: int
    trace: list[str]


def _history_text(history: list[BaseMessage] | None) -> str:
    parts = []
    for msg in trim_history(history):
        role = "usuario" if msg.type == "human" else "asistente"
        parts.append(f"{role}: {msg.content}")
    return "\n".join(parts)


def _inc(state: AgentState, node: str) -> AgentState:
    return {"trace": [*state.get("trace", []), node], "llm_calls": state.get("llm_calls", 0)}


def _document_query(text: str) -> str:
    query = text.casefold()
    if re.search(r"\btck-\d{4}\b", query):
        return ""
    if re.search(r"\bbenchmark\s+(?:de\s+)?smac\b", query):
        return "benchmark"
    if re.search(r"\b(?:hay|existen|detectaron)\s+(?:nodos lentos|rezagados|stragglers)\b", query):
        return "stragglers"
    if re.search(r"\bhall?a[sz]gos?\s+(?:existen|hay)\b|\b(?:hay|existen)\s+hall?a[sz]gos?\b", query):
        return "findings"
    if SCENARIO_ID.casefold() in query:
        if re.search(r"\bnodos lentos\b|\bstragglers\b", query):
            return "stragglers"
        if re.search(r"\bhallazgos\b|\banomal[ií]as\b", query):
            return "findings"
        return "progress"
    if re.search(
        r"\b(?:[úu]ltim[oa]|m[aá]s reciente)\s+experimento\b"
        r"|\bexperimento\s+(?:de|en)\s+n[eé]bula\b"
        r"|\b(?:sigue|va|avanza)\s+(?:la\s+)?simulaci[oó]n\b"
        r"|\bestado\s+de\s+la\s+simulaci[oó]n\b",
        query,
    ):
        return "progress"
    return ""


def build_app(draft_params: dict | None = None, router_prompt=ROUTER_PROMPT_FEWSHOT, answer=None, judge=None, router=None):
    router_c = router or (make_router_chain(router_prompt) if router_prompt is not ROUTER_PROMPT_FEWSHOT else route_chain)
    answer_c = answer or (make_answer_chain(draft_params) if draft_params else answer_chain)
    judge_c = judge or judge_chain

    def route_node(state: AgentState) -> AgentState:
        document_query = _document_query(state["user_input"])
        if document_query:
            return {
                **_inc(state, "route"),
                "route": "faq",
                "route_reason": "Consulta sobre resultados documentados de NEBULA",
                "document_query": document_query,
            }
        decision = router_c.invoke({"user_input": state["user_input"], "history": _history_text(state.get("history"))})
        if isinstance(decision, dict):
            decision = RouteDecision.model_validate(decision)
        route = route_from_decision(decision)
        return {
            **_inc(state, "route"),
            "llm_calls": state.get("llm_calls", 0) + 1,
            "route": route,
            "route_reason": decision.reason,
            "retries": state.get("retries", 0),
        }

    def faq_retrieve_node(state: AgentState) -> AgentState:
        document_query = state.get("document_query")
        if document_query:
            document = (
                read_smac_benchmark.invoke({})
                if document_query == "benchmark"
                else read_dfl_snapshot.invoke({"section": document_query})
            )
            return {
                **_inc(state, "faq_retrieve"),
                "context": {"kb": document},
                "draft": document,
            }
        ctx = context_chain.invoke({"user_input": state["user_input"]})
        return {**_inc(state, "faq_retrieve"), "llm_calls": state.get("llm_calls", 0) + 1, "context": ctx}

    def ticket_lookup_node(state: AgentState) -> AgentState:
        m = re.search(r"TCK-\d{4}", state.get("user_input", ""), re.I)
        ticket_id = m.group(0).upper() if m else ""
        info = lookup_ticket.invoke({"ticket_id": ticket_id}) if ticket_id else "NOT_FOUND"
        ctx = {"kb": "", "entities": {"ticket_ids": [ticket_id] if ticket_id else []}}
        try:
            ctx = context_chain.invoke({"user_input": state["user_input"]})
        except Exception:
            pass
        return {
            **_inc(state, "ticket_lookup"),
            "llm_calls": state.get("llm_calls", 0) + 1,
            "ticket_info": info,
            "context": ctx,
        }

    def escalate_node(state: AgentState) -> AgentState:
        text = state.get("user_input", "")
        priority = "high" if re.search(r"urgente|no funciona|ca[íi]da|ataque|cr[ií]tico|fuga", text, re.I) else "medium"
        esc_id = create_escalation.invoke({"summary": text[:300], "priority": priority})
        return {
            **_inc(state, "escalate"),
            "ticket_info": f"Escalación creada: {esc_id} (priority={priority})",
            "context": {"kb": "", "entities": {}},
        }

    def clarify_node(state: AgentState) -> AgentState:
        return {
            **_inc(state, "clarify"),
            "draft": "Necesito más información para ayudarte. ¿Puedes indicar el ID de ticket (TCK-0001), el nodo afectado o la métrica/hallazgo que observas?",
            "check_passed": True,
            "check_reason": "clarificación directa",
        }

    def draft_node(state: AgentState) -> AgentState:
        ctx = state.get("context", {})
        answer = answer_c.invoke(
            {
                "context": ctx.get("kb", "") if isinstance(ctx, dict) else str(ctx),
                "ticket_info": state.get("ticket_info", ""),
                "entities": ctx.get("entities", "") if isinstance(ctx, dict) else "",
                "history": _history_text(state.get("history")),
                "user_input": state["user_input"],
                "check_reason": state.get("check_reason", ""),
            }
        )
        return {**_inc(state, "draft"), "llm_calls": state.get("llm_calls", 0) + 1, "draft": str(answer).strip()}

    def check_node(state: AgentState) -> AgentState:
        ctx = state.get("context", {})
        verdict = judge_c.invoke(
            {
                "user_input": state["user_input"],
                "context": ctx.get("kb", "") if isinstance(ctx, dict) else str(ctx),
                "answer": state.get("draft", ""),
            }
        )
        if isinstance(verdict, dict):
            verdict = JudgeVerdict.model_validate(verdict)
        retries = state.get("retries", 0)
        passed = verdict.passed
        if not passed:
            retries += 1
        return {
            **_inc(state, "check"),
            "llm_calls": state.get("llm_calls", 0) + 1,
            "check_passed": passed,
            "check_reason": verdict.reason,
            "retries": retries,
        }

    def finalize_node(state: AgentState) -> AgentState:
        final = state.get("draft", "").strip() or "No pude generar una respuesta segura con el contexto disponible."
        history = [*state.get("history", []), HumanMessage(content=state["user_input"]), AIMessage(content=final)]
        return {**_inc(state, "finalize"), "final_answer": final, "history": trim_history(history)}

    def after_check(state: AgentState) -> str:
        if state.get("check_passed") or state.get("retries", 0) >= MAX_RETRIES:
            return "finalize"
        return "draft"

    g = StateGraph(AgentState)
    g.add_node("route", route_node)
    g.add_node("faq_retrieve", faq_retrieve_node)
    g.add_node("ticket_lookup", ticket_lookup_node)
    g.add_node("escalate", escalate_node)
    g.add_node("clarify", clarify_node)
    g.add_node("draft", draft_node)
    g.add_node("check", check_node)
    g.add_node("finalize", finalize_node)

    g.add_edge(START, "route")
    g.add_conditional_edges(
        "route",
        lambda s: s["route"],
        {"faq": "faq_retrieve", "ticket": "ticket_lookup", "escalate": "escalate", "clarify": "clarify"},
    )
    g.add_conditional_edges(
        "faq_retrieve",
        lambda state: "finalize" if state.get("document_query") else "draft",
        {"finalize": "finalize", "draft": "draft"},
    )
    g.add_edge("ticket_lookup", "draft")
    g.add_edge("escalate", "draft")
    g.add_edge("clarify", "finalize")
    g.add_edge("draft", "check")
    g.add_conditional_edges("check", after_check, {"finalize": "finalize", "draft": "draft"})
    g.add_edge("finalize", END)
    return g.compile()


app = build_app()
