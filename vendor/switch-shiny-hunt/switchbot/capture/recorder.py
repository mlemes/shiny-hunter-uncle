"""Record an encounter from the HDMI dongle and reduce it to a modelling clip.

A *clip* is the unit every other module consumes: a uint8 array of shape
(frames, 180, 320, 3) in BGR, i.e. the 720p capture block-averaged 4x in both
axes. A shiny is a whole-body colour shift, so 4x downsampling loses almost
nothing and cuts the cell count 16-fold (see docs/TASKS.md, "Fixed design
decisions").

The pure helpers here (downsample, frame_count, signal_present and friends) are
testable with no dongle attached; cv2 is imported lazily inside `record` only.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from switchbot.core.media import DOWNSAMPLE, FPS

CAPTURE_W = 1280
CAPTURE_H = 720
SCALES = (1, 2, 4)  # block-average factors record() accepts
CLIP_H = CAPTURE_H // DOWNSAMPLE  # 180
CLIP_W = CAPTURE_W // DOWNSAMPLE  # 320
CLIP_SHAPE = (CLIP_H, CLIP_W, 3)
DEFAULT_MARGIN_S = 2.0  # extra seconds recorded so the t=0 cue is inside the clip
WARMUP_FRAMES = 5  # the dongle needs a few frames before exposure settles
# Live view for dashboard.py: every captured frame (30 a second) is offered to a
# preview.PreviewWriter, which writes the newest one as a full 720p JPEG on its own thread and
# skips frames while busy, so the capture loop never waits for an encode (docs/DATA.md
# "Live frame"). Until 2026-10-05 every 3rd frame was encoded inline (10 a second).
PREVIEW_EVERY = 1
PREVIEW_QUALITY = 80

# Signal-present guard. A sleeping console makes the dongle emit a colour-bar test
# pattern that reads as a perfectly healthy 30fps stream, so "frames arrived" is not
# evidence of a game.
#
# Measured on this dongle, 2026-09-21 (both at 180x320 after downsampling):
#   colour bars : mean vertical variance 0.000, 15 distinct colours per frame
#   live game   : mean vertical variance 410-414, ~8,900 distinct colours per frame
# The bars are eight full-height vertical stripes, so every column is constant top to
# bottom -- a signature no game frame has. NOTE: motion is *not* usable as the guard.
# The bars' temporal behaviour was never measured (the console was awake during these
# measurements), while a quiet game screen showed only 0.08 mean motion per cell -- too
# little to separate the two safely. Only an exactly-frozen capture is treated as dead.
MIN_MEAN_LEVEL = 2.0  # below this the frame is black => no HDMI signal at all
MIN_VERTICAL_VARIANCE = 5.0  # bars measure 0.0, the game 410+
MIN_DISTINCT_COLOURS = 64  # bars measure 15, the game ~8,900


class SignalError(RuntimeError):
    """Raised when the capture delivered no usable game signal."""


def check_geometry(frame: np.ndarray) -> None:
    """Verify that a captured frame has the expected (CAPTURE_H, CAPTURE_W, 3) shape.

    Raises SignalError naming the actual shape if the negotiated capture geometry
    does not match.
    """
    expected = (CAPTURE_H, CAPTURE_W, 3)
    arr = np.asarray(frame)
    if arr.shape != expected:
        raise SignalError(f"unexpected capture geometry: expected {expected}, got {arr.shape}")


def frame_count(seconds: float, fps: int = FPS) -> int:
    """Number of frames in `seconds` of capture, rounded to the nearest frame."""
    return int(round(seconds * fps))


def downsample(frame: np.ndarray, factor: int = DOWNSAMPLE) -> np.ndarray:
    """Block-average a single (h, w, 3) frame by `factor` in both spatial axes.

    Returns uint8, the same dtype the capture delivers. `h` and `w` must be
    divisible by `factor`.
    """
    arr = np.asarray(frame)
    if arr.ndim != 3:
        raise ValueError(f"expected a (h, w, c) frame, got shape {arr.shape}")
    h, w, c = arr.shape
    if h % factor or w % factor:
        raise ValueError(f"frame {h}x{w} is not divisible by factor {factor}")
    blocks = arr.reshape(h // factor, factor, w // factor, factor, c)
    return blocks.mean(axis=(1, 3)).round().astype(np.uint8)


def downsample_clip(frames: np.ndarray, factor: int = DOWNSAMPLE) -> np.ndarray:
    """Block-average every frame of a (f, h, w, 3) stack. Returns uint8."""
    arr = np.asarray(frames)
    if arr.ndim != 4:
        raise ValueError(f"expected a (f, h, w, c) clip, got shape {arr.shape}")
    f, h, w, c = arr.shape
    if h % factor or w % factor:
        raise ValueError(f"frames {h}x{w} are not divisible by factor {factor}")
    blocks = arr.reshape(f, h // factor, factor, w // factor, factor, c)
    return blocks.mean(axis=(2, 4)).round().astype(np.uint8)


def motion_level(clip: np.ndarray) -> float:
    """Mean absolute level change between consecutive frames, per cell.

    0.0 means every frame is bit-identical, i.e. the capture is frozen. This is
    only a freeze check: a quiet game scene measured just 0.08, so a non-zero
    motion level is not by itself evidence of a live game.
    """
    arr = np.asarray(clip, dtype=np.int16)
    if arr.shape[0] < 2:
        return 0.0
    return float(np.abs(np.diff(arr, axis=0)).mean())


def vertical_variance(frame: np.ndarray) -> float:
    """Mean variance down each column of a frame.

    The dongle's test pattern is full-height vertical bars, so every column is
    constant and this is exactly 0.0; any real game frame is far from it.
    """
    return float(np.asarray(frame, dtype=np.float64).var(axis=0).mean())


def distinct_colours(frame: np.ndarray) -> int:
    """Number of distinct BGR triples in a frame (test pattern: 15)."""
    arr = np.asarray(frame)
    return int(np.unique(arr.reshape(-1, arr.shape[-1]), axis=0).shape[0])


def looks_like_test_pattern(
    clip: np.ndarray,
    min_variance: float = MIN_VERTICAL_VARIANCE,
    min_colours: int = MIN_DISTINCT_COLOURS,
) -> bool:
    """True if no frame in the clip carries real image content.

    Judged on the *best* frame, so a legitimate flash-to-white frame inside a
    real encounter cannot condemn the clip.

    Stops at the first frame with real content: checking all 600 frames of a live clip
    took 19.7 s (distinct_colours is 32 ms a frame), measured 2026-09-23.
    """
    arr = np.asarray(clip)
    if arr.ndim != 4 or arr.shape[0] == 0:
        return True
    for f in arr:
        if vertical_variance(f) >= min_variance or distinct_colours(f) >= min_colours:
            return False
    return True


def signal_present(clip: np.ndarray, min_mean: float = MIN_MEAN_LEVEL) -> bool:
    """True if `clip` looks like a live game feed.

    Rejects: an empty or one-frame clip, a black clip (HDMI down), an exactly
    frozen capture, and the dongle's colour-bar test pattern (console asleep).
    """
    arr = np.asarray(clip)
    if arr.ndim != 4 or arr.shape[0] < 2:
        return False
    if float(arr.mean()) < min_mean:
        return False
    if motion_level(arr) == 0.0:  # every frame bit-identical: the capture is frozen
        return False
    return not looks_like_test_pattern(arr)


def write_preview(frame: np.ndarray, path: Path) -> None:
    """Overwrite `path` with `frame` as a JPEG, via `<path>.tmp` and os.replace.

    Any failure is ignored: the live view must never fail or delay a recording.
    """
    try:
        import cv2

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_QUALITY])
        if not ok:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(buf.tobytes())
        os.replace(tmp, path)
    except Exception:
        pass


def record(
    seconds: float,
    margin: float = DEFAULT_MARGIN_S,
    fps: int = FPS,
    factor: int = DOWNSAMPLE,
    check_signal: bool = True,
    preview: Path | None = None,
    *,
    scale: int = DOWNSAMPLE,
) -> np.ndarray:
    """Capture `seconds + margin` seconds from the dongle as a downsampled clip.

    Returns uint8 of shape (frame_count(seconds + margin), 720 / scale, 1280 / scale, 3).
    `scale` in SCALES is the block-average factor and replaces `factor` when it is not the
    default; other values raise ValueError.
    Raises SignalError if the capture device cannot be opened, delivers short,
    or fails the signal-present guard. If preview is a path, every full-resolution frame is
    offered to a PreviewWriter that overwrites it (write_preview) on its own thread.
    """
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}, got {scale}")
    if scale != DOWNSAMPLE:
        factor = scale
    import cv2  # lazy: only needed on the capture PC, not for tests

    from switchbot.capture import vision
    from switchbot.capture.preview import PreviewWriter

    wanted = frame_count(seconds + margin, fps)
    try:
        dev = vision.resolve_video_dev()
    except RuntimeError as e:  # dongle absent or not found by name
        raise SignalError(f"capture device not found: {e}") from e
    cap = cv2.VideoCapture(dev)
    writer = PreviewWriter(preview, write_preview) if preview is not None else None
    try:
        if not cap.isOpened():
            raise SignalError(f"could not open /dev/video{dev}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_H)
        for _ in range(WARMUP_FRAMES):
            cap.read()

        frames: list[np.ndarray] = []
        for i in range(wanted):
            ok, frame = cap.read()
            if not ok:
                break
            if i == 0:
                check_geometry(frame)
            if writer is not None and i % PREVIEW_EVERY == 0:
                writer.submit(frame)
            frames.append(downsample(frame, factor))
    finally:
        cap.release()
        if writer is not None:
            writer.close()

    if len(frames) != wanted:
        raise SignalError(f"capture short: expected {wanted} frames, got {len(frames)}")
    clip = np.stack(frames)
    if check_signal and not signal_present(clip):
        raise SignalError(
            "no live game signal: the clip is black, frozen, or the dongle's "
            "colour-bar test pattern (console asleep or disconnected?)"
        )
    return clip
