import json

from src.tools import create_escalation_impl, lookup_ticket_impl, search_kb_impl


def test_lookup_ticket_found():
    out = lookup_ticket_impl("TCK-0001")
    data = json.loads(out)
    assert data["id"] == "TCK-0001"


def test_lookup_ticket_not_found():
    assert lookup_ticket_impl("TCK-9999") == "NOT_FOUND"


def test_create_escalation(tmp_path, monkeypatch):
    import src.tools as tools

    monkeypatch.setattr(tools, "ESCALATIONS_FILE", tmp_path / "escalations.jsonl")
    esc_id = tools.create_escalation_impl("Nodo caído", "high")
    assert esc_id.startswith("ESC-")
    lines = (tmp_path / "escalations.jsonl").read_text().strip().splitlines()
    rec = json.loads(lines[-1])
    assert rec["priority"] == "high"


def test_search_kb_returns_text():
    out = search_kb_impl("agregador Krum")
    assert isinstance(out, str)
    assert len(out) > 0
