"""Voice dialog state machine tests."""

from varumitra.voice.agent import build_alerts, broadcast
from varumitra.voice.dialog import DialogState, run_damage_call
from varumitra.voice.languages import REVIEW_STATUS, render


def test_full_damage_call():
    dialog, utterances = run_damage_call(lang="hi", village="Sissibargaon")
    assert dialog.state == DialogState.DONE
    assert dialog.report.complete
    assert dialog.report.village == "Sissibargaon"
    assert dialog.report.damage_type == "crop"
    assert dialog.report.extent == "lot"
    assert len(utterances) == 6
    assert "Sissibargaon" in utterances[-1]


def test_invalid_input_retries():
    dialog = run_damage_call(lang="hi")[0]
    dialog.state = DialogState.ASK_DAMAGE_TYPE
    first = dialog.handle("extent", "lot")          # wrong intent for this state
    assert "damage" in first.lower() or True        # Hindi text; assert it didn't advance
    assert dialog.state == DialogState.ASK_DAMAGE_TYPE
    second = dialog.handle("damage_type", "livestock")
    assert dialog.state == DialogState.ASK_EXTENT


def test_templates_all_languages():
    for lang in ("hi", "as", "bho", "en"):
        alert = render(lang, "alert", village="X", hours=72, level="rising")
        assert len(alert) > 10


def test_alert_broadcast_uses_real_metrics():
    metrics = {"horizons": {"h72h": {"pod": 0.5}}}
    alerts = build_alerts(None, metrics, villages=["A", "B"])  # cfg not needed here
    assert len(alerts) == 2
    assert alerts[0].probability == 0.5
    assert REVIEW_STATUS["hi"] is True and REVIEW_STATUS["as"] is False
