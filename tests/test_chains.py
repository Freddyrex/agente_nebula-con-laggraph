from langchain_core.runnables import RunnableParallel

from src.chains import context_chain, route_from_decision
from src.schemas import RouteDecision


def test_context_chain_is_parallel_with_two_branches():
    assert isinstance(context_chain, RunnableParallel)
    assert set(context_chain.steps__) == {"kb", "entities"}


def test_router_forces_clarify_on_low_confidence():
    low = RouteDecision(route="faq", confidence=0.49, reason="duda")
    high = RouteDecision(route="ticket", confidence=0.90, reason="claro")
    assert route_from_decision(low) == "clarify"
    assert route_from_decision(high) == "ticket"
