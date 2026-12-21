"""End-to-end test on a Modalix DevKit: the packaged clip must yield known plates, each on one vehicle.

Runs the app on assets/samples/demo_license_plate_recognition_input.mp4 with the three compiled models and checks the
per-frame metadata it sends to a local UDP listener against configs/config.yaml (testing.e2e):

* it reads at least `min_plates` plates, and every plate in `expected_plates`;
* no frame shows the same plate on two vehicles;
* a vehicle's plate, once shown, does not flip to a different plate and back.

Skipped on hosts without pyneat or without the models and clip.

Environment:
  LPR_MODELS_DIR                       Directory holding the *_mpk.tar.gz files (default: models/)
  LPR_METADATA_PORT, LPR_VIDEO_PORT    Local UDP ports (default 9100, 9000)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from tests.utils.metadata_json_listener import MetadataJsonListener  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MAIN_PY = REPO_ROOT / "src" / "lpr" / "main.py"
CONFIG = REPO_ROOT / "configs" / "config.yaml"
INSIGHT_HOST = "127.0.0.1"
SAVE_EVERY = 50
TIMEOUT_S = 900


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


@pytest.mark.e2e
def test_clip_reads_known_plates_without_ambiguity(tmp_path):
    pytest.importorskip("pyneat")
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")

    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    expected = raw["testing"]["e2e"]
    models_dir = Path(os.environ.get("LPR_MODELS_DIR", REPO_ROOT / "models"))
    paths = {key: models_dir / Path(raw["models"][key]["path"]).name for key in ("vehicle", "plate", "ocr")}
    clip = REPO_ROOT / raw["source"]["video_path"]
    missing = [str(p) for p in (*paths.values(), clip) if not p.is_file() or p.stat().st_size < 1024]
    if missing:
        pytest.skip(f"models or clip not found: {', '.join(missing)}")

    metadata_port = _env_int("LPR_METADATA_PORT", 9100)
    output_dir = tmp_path / "out"
    for key, path in paths.items():
        raw["models"][key]["path"] = str(path)
    raw["models"]["vehicle"]["labels"] = str(REPO_ROOT / raw["models"]["vehicle"]["labels"])
    raw["models"]["ocr"]["dictionary"] = str(REPO_ROOT / raw["models"]["ocr"]["dictionary"])
    raw["source"].update(type="video_file", video_path=str(clip), loop=False)
    raw["output"].update(dir=str(output_dir), save_every=SAVE_EVERY)
    raw["output"]["insight"].update(host=INSIGHT_HOST, channel=0, metadata_port=metadata_port,
                                    video_port=_env_int("LPR_VIDEO_PORT", 9000))
    raw["runtime"].update(frames=0, realtime=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    messages = []
    with MetadataJsonListener(INSIGHT_HOST, metadata_port, num_ports=1, metadata_type="licence-plates",
                              data_array_key="vehicles") as listener:
        proc = subprocess.Popen([sys.executable, str(MAIN_PY), "--config", str(config_path)], cwd=str(REPO_ROOT),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        deadline = time.monotonic() + TIMEOUT_S
        while proc.poll() is None and time.monotonic() < deadline:
            messages.extend(listener.drain_pending().messages)
            time.sleep(0.01)
        if proc.poll() is None:
            proc.kill()
        stdout, stderr = proc.communicate()
        time.sleep(0.5)
        messages.extend(listener.drain_pending().messages)

    assert proc.returncode == 0, f"stdout:\n{stdout}\nstderr:\n{stderr}"
    frames = int(expected["frames"])
    assert f"Done: {frames} frames" in stdout
    assert messages, "no frame metadata was received"
    payloads = [json.loads(message.payload)["data"] for message in messages]

    read: set[str] = set()
    history: dict[int, list[str]] = defaultdict(list)    # per track: distinct plates in the order shown
    for payload in payloads:
        shown = [v["plate"] for v in payload["vehicles"] if v["plate"]]
        assert len(shown) == len(set(shown)), f"a plate is shown on two vehicles at once: {payload}"
        for vehicle in payload["vehicles"]:
            plate = vehicle["plate"]
            if plate:
                read.add(plate)
                if not history[vehicle["id"]] or history[vehicle["id"]][-1] != plate:
                    history[vehicle["id"]].append(plate)
    flips = {tid: seq for tid, seq in history.items() if len(seq) != len(set(seq))}
    assert not flips, f"plates flipped back and forth: {flips}"
    assert len(read) >= int(expected["min_plates"]), f"only {len(read)} plates read: {sorted(read)}"
    missed = set(expected["expected_plates"]) - read
    assert not missed, f"expected plates not read: {sorted(missed)}; read: {sorted(read)}"
