import pytest
from pydantic import ValidationError

from src.schemas import JudgeVerdict, RouteDecision


def test_route_decision_valid():
    d = RouteDecision(route="faq", confidence=0.9, reason="ok")
    assert d.route == "faq"


def test_route_decision_invalid_route():
    with pytest.raises(ValidationError):
        RouteDecision(route="bad", confidence=0.9, reason="x")


def test_judge_verdict():
    v = JudgeVerdict(passed=True, reason="ok")
    assert v.passed is True
