"""Torch-backed scoring for the SparkleNet detector.

All heavy imports happen inside :func:`make_score_fn`, so importing this module
never requires torch, numpy, Pillow, or the prior project's ``sparkle_net``.
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any

__all__ = ["make_score_fn"]


def _load_sparkle_net() -> Any:
    sparkle_net_dir = os.environ.get("SPARKLE_NET_DIR")
    if not sparkle_net_dir:
        sparkle_net_dir = str(
            Path(__file__).resolve().parents[1]
            / "vendor" / "switch-shiny-hunt" / "switchbot" / "detectors" / "sparkle"
        )
    if sparkle_net_dir not in sys.path:
        sys.path.insert(0, sparkle_net_dir)
    import sparkle_net  # type: ignore[import-not-found]

    return sparkle_net


def make_score_fn(model_path: str | Path, *, threads: int | None = None):
    """Load a SparkleNet checkpoint once and return a clip scoring function."""

    import numpy as np
    import torch
    from PIL import Image

    sparkle_net = _load_sparkle_net()

    checkpoint = Path(model_path)
    sidecar = checkpoint.with_suffix(".json")
    with open(sidecar, "r", encoding="utf-8") as handle:
        meta = json.load(handle)

    k = meta["k"]
    ctx = 8

    if threads is not None:
        torch.set_num_threads(threads)

    net = sparkle_net.SparkleNet(k, meta["stem_maxpool"], pretrained=False)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    net.eval()

    def score(clip: Any) -> Any:
        if len(clip) == 0:
            return np.empty(0, dtype=np.float32)

        out = []
        chunk = 32
        with torch.no_grad():
            for a in range(0, len(clip), chunk):
                lo = max(0, a - k - ctx)
                hi = min(len(clip), a + chunk + ctx)
                logits, _ = net(sparkle_net.bgr_clip_to_tensor(clip[lo:hi]))
                probs = torch.sigmoid(logits.float()).numpy()
                out.append(probs[a - lo : a - lo + min(chunk, len(clip) - a)])
        return np.concatenate(out)

    def score_frames(frames: list[bytes]) -> list[float]:
        if not frames:
            return []

        images = []
        for frame in frames:
            with Image.open(io.BytesIO(frame)) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            images.append(np.ascontiguousarray(rgb[:, :, ::-1]))

        clip = np.stack(images, axis=0)
        return [float(value) for value in score(clip)]

    return score_frames
