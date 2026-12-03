"""Cadenas LangChain (R3, R4, R5). Solo Ollama (R10)."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_ollama import ChatOllama

from .config import get_node_config
from .prompts import (
    ANSWER_PROMPT,
    ENTITY_PROMPT,
    JUDGE_PROMPT,
    ROUTER_PROMPT_COT,
    ROUTER_PROMPT_FEWSHOT,
    ROUTER_PROMPT_ZEROSHOT,
)
from .schemas import JudgeVerdict, RouteDecision
from .tools import search_kb


def make_llm(node: str, draft_params: dict | None = None) -> ChatOllama:
    cfg = get_node_config(node, draft_params=draft_params)
    return ChatOllama(
        model=cfg["model"],
        temperature=cfg["temperature"],
        top_p=cfg["top_p"],
        top_k=cfg["top_k"],
        reasoning=False,
        num_predict=256,
    )


def make_router_chain(prompt=ROUTER_PROMPT_FEWSHOT):
    """Cadena de ruteo con salida estructurada y respaldo JSON tolerante.

    El respaldo se aplica en tiempo de ejecución: algunos servidores Ollama
    aceptan la cadena estructurada pero fallan al invocarla. Si eso ocurre, se
    usa ``StrOutputParser`` y un parser que extrae el primer objeto JSON.
    """
    llm = make_llm("route")
    try:
        structured = prompt | llm.with_structured_output(RouteDecision, method="json_schema")
    except Exception:
        structured = None
    text = prompt | llm | StrOutputParser() | RunnableLambda(_parse_route)

    def invoke_with_fallback(inputs):
        if structured is None:
            return text.invoke(inputs)
        try:
            return structured.invoke(inputs)
        except Exception:
            return text.invoke(inputs)

    return RunnableLambda(invoke_with_fallback)


def _parse_route(text: str) -> RouteDecision:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            obj.setdefault("route", "clarify")
            obj.setdefault("confidence", 0.4)
            obj.setdefault("reason", "parsed fallback")
            return RouteDecision.model_validate(obj)
        except Exception:
            pass
    low = text.lower()
    route = "clarify"
    if "escalate" in low or "urgente" in low:
        route = "escalate"
    elif "ticket" in low or re.search(r"tck-\d{4}", low):
        route = "ticket"
    elif "faq" in low:
        route = "faq"
    return RouteDecision(route=route, confidence=0.4, reason="fallback parse")


route_chain = make_router_chain(ROUTER_PROMPT_FEWSHOT)
route_chain_zeroshot = make_router_chain(ROUTER_PROMPT_ZEROSHOT)
route_chain_cot = make_router_chain(ROUTER_PROMPT_COT)

entity_chain = ENTITY_PROMPT | make_llm("extract_entities") | StrOutputParser()


def search_kb_fn(x: dict[str, Any]) -> str:
    # Se invoca la herramienta LangChain real (R8), no solo la función interna.
    return search_kb.invoke({"query": x.get("user_input", "")})


context_chain = RunnableParallel(
    kb=RunnableLambda(search_kb_fn),
    entities=entity_chain,
)


def route_from_decision(decision: RouteDecision | dict[str, Any]) -> str:
    if isinstance(decision, dict):
        decision = RouteDecision.model_validate(decision)
    if decision.confidence < 0.5:
        return "clarify"
    return decision.route


def make_answer_chain(draft_params: dict | None = None):
    return ANSWER_PROMPT | make_llm("draft", draft_params=draft_params) | StrOutputParser()


answer_chain = make_answer_chain()


def make_judge_chain():
    llm = make_llm("check")
    try:
        structured = JUDGE_PROMPT | llm.with_structured_output(JudgeVerdict, method="json_schema")
    except Exception:
        structured = None
    text = JUDGE_PROMPT | llm | StrOutputParser() | RunnableLambda(_parse_judge)

    def invoke_with_fallback(inputs):
        if structured is None:
            return text.invoke(inputs)
        try:
            return structured.invoke(inputs)
        except Exception:
            return text.invoke(inputs)

    return RunnableLambda(invoke_with_fallback)


def _parse_judge(text: str) -> JudgeVerdict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return JudgeVerdict.model_validate(json.loads(m.group(0)))
        except Exception:
            pass
    low = text.lower()
    passed = '"passed": true' in low or "passed: true" in low or "sí" in low
    return JudgeVerdict(passed=passed, reason="fallback parse")


judge_chain = make_judge_chain()
