from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from src.graph import build_app
from src.prompts import ANSWER_PROMPT
from src.schemas import JudgeVerdict, RouteDecision


class FakeRouter:
    def __init__(self, route, confidence=0.9):
        self.route = route
        self.confidence = confidence

    def invoke(self, _input):
        return RouteDecision(route=self.route, confidence=self.confidence, reason="fake")


class FakeJudge:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def invoke(self, _input):
        self.calls += 1
        passed = self.results[min(self.calls - 1, len(self.results) - 1)]
        return JudgeVerdict(passed=passed, reason="fake")


class FakeLLM:
    def __init__(self, responses):
        self._responses = list(responses)

    def invoke(self, _input):
        return self._responses.pop(0) if self._responses else "ok"


def _answer_chain():
    return ANSWER_PROMPT | RunnableLambda(lambda _: "Respuesta de prueba.") | StrOutputParser()


def _fake_context_chain():
    return RunnableLambda(lambda x: {"kb": "kb fake", "entities": {"nodes": [], "metrics": []}})


def test_faq_route_visits_nodes(monkeypatch):
    import src.graph as g
    monkeypatch.setattr(g, "context_chain", _fake_context_chain())
    app = build_app(router=FakeRouter("faq"), answer=_answer_chain(), judge=FakeJudge([True]))
    out = app.invoke({"user_input": "¿Qué es Krum?", "history": [], "retries": 0, "llm_calls": 0, "trace": []})
    assert out["route"] == "faq"
    assert "faq_retrieve" in out["trace"]
    assert "draft" in out["trace"]
    assert "check" in out["trace"]
    assert "finalize" in out["trace"]


def test_ticket_route_visits_nodes(monkeypatch):
    import src.graph as g
    monkeypatch.setattr(g, "context_chain", _fake_context_chain())
    app = build_app(router=FakeRouter("ticket"), answer=_answer_chain(), judge=FakeJudge([True]))
    out = app.invoke({"user_input": "Estado TCK-0001", "history": [], "retries": 0, "llm_calls": 0, "trace": []})
    assert "ticket_lookup" in out["trace"]
    assert "TCK-0001" in out.get("ticket_info", "") or "NOT_FOUND" in out.get("ticket_info", "")


def test_escalate_route_visits_nodes(tmp_path, monkeypatch):
    import src.tools as tools

    monkeypatch.setattr(tools, "ESCALATIONS_FILE", tmp_path / "escalations.jsonl")
    app = build_app(router=FakeRouter("escalate"), answer=_answer_chain(), judge=FakeJudge([True]))
    out = app.invoke({"user_input": "Ataque urgente", "history": [], "retries": 0, "llm_calls": 0, "trace": []})
    assert "escalate" in out["trace"]
    assert (tmp_path / "escalations.jsonl").exists()


def test_clarify_route_skips_draft():
    app = build_app(router=FakeRouter("clarify"), answer=_answer_chain(), judge=FakeJudge([True]))
    out = app.invoke({"user_input": "hola", "history": [], "retries": 0, "llm_calls": 0, "trace": []})
    assert "clarify" in out["trace"]
    assert "draft" not in out["trace"]
    assert "finalize" in out["trace"]


def test_check_retry_loop_stops_at_two(monkeypatch):
    import src.graph as g
    monkeypatch.setattr(g, "context_chain", _fake_context_chain())
    judge = FakeJudge([False, False, False])
    app = build_app(router=FakeRouter("faq"), answer=_answer_chain(), judge=judge)
    out = app.invoke({"user_input": "¿Qué es FedAvg?", "history": [], "retries": 0, "llm_calls": 0, "trace": []})
    assert out["retries"] == 2
    assert out["trace"].count("draft") >= 2
    assert out["trace"][-1] == "finalize"
