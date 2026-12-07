"""End-to-end UI smoke tests with Streamlit's headless AppTest (cached mode)."""
from __future__ import annotations

import json

import pytest
from streamlit.testing.v1 import AppTest

from conftest import DEALS_DIR


@pytest.fixture
def app(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)  # cached mode
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file("../app.py", default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def money(deal, key):
    gt = json.loads((DEALS_DIR / deal / "ground_truth.json").read_text(encoding="utf-8"))
    return f"${float(gt['expected'][key]):,.2f}" if float(gt["expected"][key]) >= 0 else f"-${abs(float(gt['expected'][key])):,.2f}"


def test_demo_deal_renders_ground_truth(app):
    assert [t.label for t in app.tabs] == ["Mapping", "Rules", "Certificate", "Audit"]
    assert metric(app, "Borrowing base") == money("deal_c", "borrowing_base")
    assert metric(app, "Availability") == money("deal_c", "availability")
    assert metric(app, "Citations verified") == "9/9"
    assert any("BORROWING BASE DEFICIENCY" in e.value for e in app.error)


def test_switching_demo_deal(app):
    app.sidebar.selectbox[0].select_index(1).run()
    assert not app.exception
    assert metric(app, "Borrowing base") == money("deal_b", "borrowing_base")
    assert not any("DEFICIENCY" in e.value for e in app.error)


def test_editing_concentration_cap_recomputes(app):
    before = metric(app, "Net eligible")
    inspect = next(s for s in app.selectbox if s.label == "Inspect rule")
    inspect.select("conc_obligor").run()
    cap = next(n for n in app.number_input if n.label == "Max % of eligible pool")
    assert cap.value == pytest.approx(8.0)
    cap.set_value(15.0).run()
    assert not app.exception
    assert metric(app, "Net eligible") != before
    assert metric(app, "Analyst edits") == "1"
    assert any("Analyst overrides in effect: conc_obligor" in w.value for w in app.warning)
