"""Smoke tests: import every layer, run one full engine tick.

Run: python -m tests.test_smoke  (or pytest tests/)
These are pipeline tests, not unit exhaustives — the eval harness owns
metrics.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_imports():
    import vm.config  # noqa: F401
    import vm.data.basin  # noqa: F401
    import vm.segmentation.model  # noqa: F401
    import vm.segmentation.dataset  # noqa: F401
    import vm.segmentation.train  # noqa: F401
    import vm.segmentation.infer  # noqa: F401
    import vm.forecast.model  # noqa: F401
    import vm.exposure.overlay  # noqa: F401
    import vm.voice.agent  # noqa: F401
    import vm.routing.planner  # noqa: F401
    import vm.engine.replay  # noqa: F401
    import vm.service.app  # noqa: F401


def test_basin_deterministic():
    from vm.data.basin import build_demo_basin
    import numpy as np
    b1 = build_demo_basin()
    b2 = build_demo_basin()
    assert np.allclose(b1.dem, b2.dem)
    assert b1.villages[7]["x"] == b2.villages[7]["x"]


def test_voice_loops():
    from vm.voice.agent import IntakeSession, compose_alert, get_tts
    a = compose_alert("bho", "V-009", 12, "S-02")
    assert a["script"].strip()
    s = IntakeSession(lang="hi", village="V-009")
    prompts = [s.feed("1"), s.feed("2"), s.feed("1")]
    assert s.done and s.answers["water_in_house"] is True
    assert prompts[-1]  # closing line returned
    assert get_tts("null").name == "null"


def test_engine_tick_if_models():
    from vm.config import ML_DATA
    if not (ML_DATA / "checkpoints" / "flood_unet.pt").exists():
        print("  [smoke] checkpoints missing — engine tick skipped")
        return
    from vm.engine.replay import VaruMitraEngine
    eng = VaruMitraEngine()
    rec = eng.tick()
    assert rec["step"] == 1
    assert 0.0 <= rec["water_frac"] <= 1.0
    assert eng.state()["water_png"]


if __name__ == "__main__":
    test_imports()
    test_basin_deterministic()
    test_voice_loops()
    test_engine_tick_if_models()
    print("[smoke] all pipeline tests passed")
