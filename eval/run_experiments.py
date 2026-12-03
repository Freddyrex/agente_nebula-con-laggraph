"""Ejecuta E1, E2, E3 y genera evidencia de depuración (solo Ollama)."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langchain_core.output_parsers import StrOutputParser  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402

from src.chains import answer_chain, make_answer_chain, make_router_chain  # noqa: E402
from src.config import get_node_config  # noqa: E402
from src.graph import build_app  # noqa: E402
from src.prompts import ROUTER_PROMPT_COT, ROUTER_PROMPT_FEWSHOT, ROUTER_PROMPT_ZEROSHOT  # noqa: E402
from src.tools import lookup_ticket_impl  # noqa: E402
from langchain_ollama import ChatOllama  # noqa: E402

RESULTS = ROOT / "eval" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
CASES = json.loads((ROOT / "eval" / "test_cases.json").read_text(encoding="utf-8"))


def _contains_any(text: str, expected: list[str]) -> bool:
    low = str(text).lower()
    return any(e.lower() in low for e in expected)


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_e1() -> list[dict]:
    configs = {
        "determinista": {"temperature": 0.1, "top_p": 0.9, "top_k": 20},
        "equilibrada": {"temperature": 0.6, "top_p": 0.9, "top_k": 40},
        "creativa": {"temperature": 1.0, "top_p": 0.95, "top_k": 100},
    }
    rows = []
    for name, params in configs.items():
        app = build_app(draft_params=params)
        exact_hits = 0
        consistency_scores = []
        for case in CASES:
            answers = []
            for _ in range(3):
                out = app.invoke({"user_input": case["input"], "history": [], "retries": 0, "llm_calls": 0, "trace": []})
                answers.append(out.get("final_answer", ""))
            exact_hits += sum(1 for a in answers if _contains_any(a, case.get("expected_contains", [])))
            counts = Counter(answers)
            consistency_scores.append(max(counts.values()) / 3)
        total = len(CASES) * 3
        rows.append(
            {
                "config": name,
                "temperature": params["temperature"],
                "top_p": params["top_p"],
                "top_k": params["top_k"],
                "exactitud": round(exact_hits / total, 4),
                "consistencia": round(statistics.mean(consistency_scores), 4),
            }
        )
    _write_csv(RESULTS / "e1.csv", rows)
    return rows


def run_e2() -> list[dict]:
    prompts = {"zeroshot": ROUTER_PROMPT_ZEROSHOT, "fewshot": ROUTER_PROMPT_FEWSHOT, "cot": ROUTER_PROMPT_COT}
    rows = []
    for name, prompt in prompts.items():
        chain = make_router_chain(prompt)
        ok = 0
        latencies = []
        for case in CASES:
            t0 = time.time()
            try:
                dec = chain.invoke({"user_input": case["input"], "history": ""})
                route = dec.route if hasattr(dec, "route") else dec.get("route")
            except Exception:
                route = "clarify"
            latencies.append((time.time() - t0) * 1000)
            ok += int(route == case["expected_route"])
        rows.append(
            {
                "prompt": name,
                "accuracy": round(ok / len(CASES), 4),
                "latencia_ms_media": round(statistics.mean(latencies), 2),
            }
        )
    _write_csv(RESULTS / "e2.csv", rows)
    return rows


def simple_chain_invoke(case: dict):
    t0 = time.time()
    dec = make_router_chain(ROUTER_PROMPT_FEWSHOT).invoke({"user_input": case["input"], "history": ""})
    route = dec.route if hasattr(dec, "route") else dec.get("route")
    ctx = ""
    if route == "ticket":
        import re

        m = re.search(r"TCK-\d{4}", case["input"], re.I)
        ctx = lookup_ticket_impl(m.group(0).upper()) if m else "NOT_FOUND"
    ans = answer_chain.invoke(
        {"context": ctx, "ticket_info": ctx, "entities": "", "history": "", "user_input": case["input"], "check_reason": ""}
    )
    return str(ans), 2, (time.time() - t0) * 1000


def run_e3() -> list[dict]:
    rows = []
    # cadena simple
    ok, calls, lats = 0, [], []
    for case in CASES:
        ans, c, lat = simple_chain_invoke(case)
        calls.append(c)
        lats.append(lat)
        ok += int(_contains_any(ans, case.get("expected_contains", [])))
    rows.append(
        {
            "sistema": "cadena_simple",
            "tasa_exito": round(ok / len(CASES), 4),
            "llm_calls_media": round(statistics.mean(calls), 2),
            "latencia_ms_media": round(statistics.mean(lats), 2),
        }
    )
    # grafo completo
    ok, calls, lats = 0, [], []
    app = build_app()
    for case in CASES:
        t0 = time.time()
        out = app.invoke({"user_input": case["input"], "history": [], "retries": 0, "llm_calls": 0, "trace": []})
        lats.append((time.time() - t0) * 1000)
        calls.append(out.get("llm_calls", 0))
        ok += int(_contains_any(out.get("final_answer", ""), case.get("expected_contains", [])))
    rows.append(
        {
            "sistema": "grafo_completo",
            "tasa_exito": round(ok / len(CASES), 4),
            "llm_calls_media": round(statistics.mean(calls), 2),
            "latencia_ms_media": round(statistics.mean(lats), 2),
        }
    )
    _write_csv(RESULTS / "e3.csv", rows)
    return rows


def run_debug_case() -> dict:
    """Fallo real documentado: draft sin contexto/herramientas alucina ticket."""
    case = next(c for c in CASES if c["id"] == "ticket-04")
    cfg = get_node_config("draft", {"temperature": 1.0, "top_p": 0.95, "top_k": 100})
    # num_predict acota la generación: con temperatura creativa el modelo pequeño
    # puede entrar en un bucle de repetición y producir una salida enorme.
    bad_llm = ChatOllama(
        model=cfg["model"],
        temperature=cfg["temperature"],
        top_p=cfg["top_p"],
        top_k=cfg["top_k"],
        num_predict=120,
        reasoning=False,
    )
    bad_prompt = ChatPromptTemplate.from_messages(
        [("system", "Eres asistente útil. Responde breve."), ("human", "{user_input}")]
    )
    bad_chain = bad_prompt | bad_llm | StrOutputParser()
    bad_out = bad_chain.invoke({"user_input": case["input"]})

    app = build_app()
    good = app.invoke({"user_input": case["input"], "history": [], "retries": 0, "llm_calls": 0, "trace": []})
    debug = {
        "input": case["input"],
        "expected_contains": case["expected_contains"],
        "bad_output": bad_out,
        "bad_trace": ["prompt_sin_contexto", "llm_draft"],
        "good_trace": good.get("trace", []),
        "good_output": good.get("final_answer", ""),
        "cause": "El prompt sin contexto/herramientas ni grafo no consulta lookup_ticket; con temperatura alta puede inventar estado del ticket inexistente.",
        "fix": "Usar grafo con route->ticket_lookup(lookup_ticket)->draft->check; mantener temperatura baja en route/check y validar con juez/reintento.",
    }
    (RESULTS / "debug_case.json").write_text(
        json.dumps(debug, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # No sobrescribir report/debugging.md (notas de depuración escritas a mano).
    (RESULTS / "debugging_auto.md").write_text(
        "# Depuración automática\n\n"
        f"## Input\n`{debug['input']}`\n\n"
        f"## Trace fallido\n`{debug['bad_trace']}`\n\n"
        f"## Salida fallida\n```\n{debug['bad_output']}\n```\n\n"
        f"## Causa\n{debug['cause']}\n\n"
        f"## Fix\n{debug['fix']}\n\n"
        f"## Trace corregido\n`{debug['good_trace']}`\n\n"
        f"## Salida corregida\n```\n{debug['good_output']}\n```\n",
        encoding="utf-8",
    )
    return debug


def write_summary(e1: list[dict], e2: list[dict], e3: list[dict], debug: dict) -> None:
    lines = ["# Resumen de Experimentos\n\n## E1 - Parámetros\n"]
    lines += [f"- {r}\n" for r in e1]
    lines.append("\n## E2 - Prompting\n")
    lines += [f"- {r}\n" for r in e2]
    lines.append("\n## E3 - Agente\n")
    lines += [f"- {r}\n" for r in e3]
    lines.append("\n## Depuración\n")
    lines.append(f"- Input: {debug['input']}\n- Causa: {debug['cause']}\n- Fix: {debug['fix']}\n")
    (RESULTS / "summary.md").write_text("".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimentos E1-E3 del agente NEBULA/SMAC")
    parser.add_argument(
        "--only",
        choices=["e1", "e2", "e3", "debug", "all"],
        default="all",
        help="Ejecuta solo una parte (por defecto: all).",
    )
    args = parser.parse_args()

    e1 = run_e1() if args.only in {"e1", "all"} else []
    e2 = run_e2() if args.only in {"e2", "all"} else []
    e3 = run_e3() if args.only in {"e3", "all"} else []
    debug = run_debug_case() if args.only in {"debug", "all"} else None

    if e1 and e2 and e3 and debug:
        write_summary(e1, e2, e3, debug)
    print(f"OK {RESULTS}")


if __name__ == "__main__":
    main()
