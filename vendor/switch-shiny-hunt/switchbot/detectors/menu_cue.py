"""Read a game's battle menu from a frame: is a menu up, which row is highlighted?

Every ROI in a game profile is written in 1280x720 units and rescaled to the
frame actually captured, so one profile works at any capture resolution; pixel counts
(``min_pixels``, ``HIGHLIGHT_PIXELS``) are 1280x720 units too and scale with the frame area.
Cues are bright pixels, measured as ``min(R, G, B)`` so a coloured highlight does not
count: the selected row's bracket is white.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REF_W = 1280
REF_H = 720
HIGHLIGHT_BRIGHT = 200
HIGHLIGHT_PIXELS = 100


def load_profile(path: str | Path) -> dict:
    """Read a game profile JSON file and return it as a dict."""
    return json.loads(Path(path).read_text())


def _clip_roi(roi: Sequence[float], w: int, h: int) -> tuple[int, int, int, int]:
    """Rescale a 1280x720 ROI to (w, h) and clamp it inside the frame."""
    sx, sy = w / REF_W, h / REF_H
    x0, y0, x1, y1 = (int(round(v * s)) for v, s in zip(roi, (sx, sy, sx, sy), strict=True))
    return (
        max(0, min(w, x0)),
        max(0, min(h, y0)),
        max(0, min(w, x1)),
        max(0, min(h, y1)),
    )


def _scaled(count: float, w: int, h: int) -> float:
    """Scale a 1280x720 pixel count to a (w, h) frame, so a cue counts the same at any size."""
    return count * (w * h) / (REF_W * REF_H)


def cue_present(
    frame_bgr: np.ndarray,
    rois: Iterable[Sequence[float]],
    min_bright: int,
    min_pixels: int,
) -> bool:
    """True when any ROI holds at least min_pixels pixels brighter than min_bright (counts
    are 1280x720 units and scaled to the frame, so a smaller capture gives the same answer)."""
    frame = np.asarray(frame_bgr)
    h, w = frame.shape[:2]
    need = _scaled(min_pixels, w, h)
    for roi in rois:
        x0, y0, x1, y1 = _clip_roi(roi, w, h)
        if x1 <= x0 or y1 <= y0:
            continue
        patch = frame[y0:y1, x0:x1, :3]
        if int((patch.min(axis=2) > min_bright).sum()) >= need:
            return True
    return False


def menu_row(frame_bgr: np.ndarray, profile: dict) -> int | None:
    """Index of the single highlighted button row, or None when zero or several are lit."""
    rows = [(name, centre_y) for name, centre_y in profile["buttons"]]
    return button_highlight(frame_bgr, rows, profile["x_range"], profile["half_height"])


def battle_started(frame_bgr: np.ndarray, profile: dict) -> bool:
    """True when the battle_start cue is visible and exactly one button row is lit."""
    cue = profile["battle_start"]
    return menu_row(frame_bgr, profile) is not None and cue_present(
        frame_bgr, cue["rois"], cue["min_bright"], cue["min_pixels"]
    )


def run_selected(frame_bgr: np.ndarray, profile: dict) -> bool:
    """True when the Run row is the only lit row and the run_selected cue is visible."""
    cue = profile["run_selected"]
    names = [name for name, _centre_y in profile["buttons"]]
    index = menu_row(frame_bgr, profile)
    return (
        index is not None
        and names[index] == "run"
        and cue_present(frame_bgr, cue["rois"], cue["min_bright"], cue["min_pixels"])
    )


def button_highlight(
    frame_bgr: np.ndarray,
    rows: Iterable[tuple[str, float]],
    x_range: Sequence[float],
    half_height: int,
) -> int | None:
    """Index of the single highlighted row, or None when zero or several are lit."""
    frame = np.asarray(frame_bgr)
    h, w = frame.shape[:2]
    x0, x1 = (max(0, min(w, int(round(v * w / REF_W)))) for v in x_range)
    sy = h / REF_H
    need = _scaled(HIGHLIGHT_PIXELS, w, h)
    hits: list[int] = []
    for index, (_name, centre_y) in enumerate(rows):
        top = int(round((centre_y - half_height) * sy))
        bottom = int(round((centre_y + half_height) * sy))
        top, bottom = max(0, min(h, top)), max(0, min(h, bottom))
        if bottom <= top or x1 <= x0:
            continue
        patch = frame[top:bottom, x0:x1, :3]
        if int((patch.min(axis=2) > HIGHLIGHT_BRIGHT).sum()) > need:
            hits.append(index)
    return hits[0] if len(hits) == 1 else None


def text_box_open(frame_bgr: np.ndarray, profile: Mapping[str, Any]) -> bool:
    """True when the profile's text_box (dialogue box) cue is visible in the frame.

    A profile written before the cue existed has no "text_box" key: it returns False, so the
    caller keeps its old behaviour instead of guessing.
    """
    cue = profile.get("text_box")
    if cue is None:
        return False
    return cue_present(frame_bgr, cue["rois"], cue["min_bright"], cue["min_pixels"])
