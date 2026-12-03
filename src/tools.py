"""Herramientas del agente (R8)."""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

from .config import EMBED_MODEL

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
KB_DIR = DATA_DIR / "kb"
TICKETS_FILE = DATA_DIR / "tickets.json"
ESCALATIONS_FILE = DATA_DIR / "escalations.jsonl"

_VECTOR_STORE: InMemoryVectorStore | None = None


def _load_kb_docs() -> list[tuple[str, str]]:
    docs = []
    for path in sorted(KB_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            docs.append((text, path.name))
    return docs


def get_vector_store() -> InMemoryVectorStore | None:
    global _VECTOR_STORE
    if _VECTOR_STORE is not None:
        return _VECTOR_STORE
    docs = _load_kb_docs()
    if not docs:
        return None
    try:
        embeddings = OllamaEmbeddings(model=os.getenv("EMBED_MODEL", EMBED_MODEL))
        texts = [t for t, _ in docs]
        metas = [{"source": s} for _, s in docs]
        _VECTOR_STORE = InMemoryVectorStore.from_texts(texts, embeddings, metadatas=metas)
    except Exception:
        _VECTOR_STORE = None
    return _VECTOR_STORE


def _simple_kb_search(query: str, k: int = 3) -> str:
    q = query.lower()
    scored: list[tuple[int, str]] = []
    for text, source in _load_kb_docs():
        score = sum(text.lower().count(tok) for tok in re.findall(r"\w+", q) if len(tok) > 3)
        if score:
            scored.append((score, f"[{source}] {text[:500]}"))
    scored.sort(key=lambda x: x[0], reverse=True)
    return "\n\n".join(s for _, s in scored[:k]) or "No se encontró contexto relevante en KB."


@tool
def read_smac_benchmark() -> str:
    """Lee la ficha del benchmark SMAC documentado en la base RAG."""
    try:
        text = (KB_DIR / "benchmark_smac.md").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        text = ""
    return text or "No hay una ficha disponible del benchmark SMAC en la base de conocimiento."


SCENARIO_ID = "nebula_DFL_2026_11_27_04_41_10"
SCENARIO_SECTIONS = {
    "progress": "Progreso y métricas",
    "stragglers": "Nodos lentos",
    "findings": "Hallazgos",
}


@tool
def read_dfl_snapshot(section: str) -> str:
    """Recupera una sección de los cortes registrados del escenario DFL."""
    heading = SCENARIO_SECTIONS[section]
    try:
        text = (KB_DIR / f"{SCENARIO_ID}.md").read_text(encoding="utf-8")
    except FileNotFoundError:
        text = ""
    body = text.partition(f"\n## {heading}\n")[2].partition("\n## ")[0].strip()
    if not body:
        return f"No hay datos de {heading.lower()} para el escenario {SCENARIO_ID}."
    return f"**Escenario:** {SCENARIO_ID} · Corte histórico\n\n{body}"


def search_kb_impl(query: str) -> str:
    store = get_vector_store()
    if store is None:
        return _simple_kb_search(query)
    try:
        docs = store.similarity_search(query, k=3)
        chunks = []
        for d in docs:
            src = d.metadata.get("source", "kb")
            chunks.append(f"[{src}] {d.page_content[:500]}")
        return "\n\n".join(chunks) or "No se encontró contexto relevante en KB."
    except Exception:
        return _simple_kb_search(query)


def lookup_ticket_impl(ticket_id: str) -> str:
    tid = ticket_id.strip().upper()
    if not TICKETS_FILE.exists():
        return "NOT_FOUND"
    try:
        tickets = json.loads(TICKETS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return "NOT_FOUND"
    for t in tickets:
        if str(t.get("id", "")).upper() == tid:
            return json.dumps(t, ensure_ascii=False)
    return "NOT_FOUND"


def create_escalation_impl(summary: str, priority: str) -> str:
    pr = priority.lower().strip()
    if pr not in {"low", "medium", "high"}:
        pr = "medium"
    ESCALATIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    existing = 0
    if ESCALATIONS_FILE.exists():
        existing = sum(1 for line in ESCALATIONS_FILE.read_text(encoding="utf-8").splitlines() if line.strip())
    esc_id = f"ESC-{existing + 1:04d}"
    record = {
        "id": esc_id,
        "summary": summary[:500],
        "priority": pr,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    with ESCALATIONS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return esc_id


@tool
def search_kb(query: str) -> str:
    """Busca en la base de conocimiento NEBULA/SMAC y devuelve hasta 3 fragmentos relevantes."""
    return search_kb_impl(query)


@tool
def lookup_ticket(ticket_id: str) -> str:
    """Busca un ticket por ID (TCK-0001) en data/tickets.json."""
    return lookup_ticket_impl(ticket_id)


@tool
def create_escalation(summary: str, priority: str) -> str:
    """Crea una escalación en data/escalations.jsonl. priority: low|medium|high."""
    return create_escalation_impl(summary, priority)
