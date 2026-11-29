import importlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "vendor" / "switch-shiny-hunt"


def test_live_switchbot_imports_from_default_prior(monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    monkeypatch.syspath_prepend(str(PRIOR))
    modules = (
        "switchbot.control.controller",
        "switchbot.control.steps",
        "switchbot.detectors.menu_cue",
        "switchbot.methods.menu_flee",
        "switchbot.capture.vision",
    )
    for name in modules:
        importlib.import_module(name)


def test_vendored_game_target_and_model_metadata_exist():
    assert (PRIOR / "games" / "bdsp.json").is_file()
    assert (PRIOR / "targets" / "bdsp_gastly" / "buttons.csv").is_file()
    metadata = json.loads((ROOT / "models" / "sparkle_v4.json").read_text())
    assert isinstance(metadata, dict)


def test_eval_has_no_personal_paths():
    forbidden = ("/home/mlemes", "/tmp/claude", "/mnt/hdd1")
    for path in (ROOT / "eval").rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert not any(token.encode() in content for token in forbidden), path
