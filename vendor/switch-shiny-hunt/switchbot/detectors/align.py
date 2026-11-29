"""Find t=0 in a recording and crop it to exactly T frames.

t=0 is taken from a visual cue in the stream rather than a fixed delay after the
controller input, so alignment survives load-time jitter: the recorder captures
`n + margin` seconds and this module locates the cue and cuts the modelling
window from it.

The cue is the frame of maximum whole-frame luminance change -- the encounter
transition (screen flash / wipe) is by far the largest such change in the
window. Pure numpy: no cv2, no dongle.
"""

from __future__ import annotations

import numpy as np

# BGR -> luma weights (Rec. 601), matching the channel order OpenCV delivers.
BGR_LUMA = (0.114, 0.587, 0.299)


class CueError(ValueError):
    """Raised when the t=0 cue cannot be located in a recording."""


def luminance(clip: np.ndarray) -> np.ndarray:
    """Whole-frame mean luminance per frame: (f, h, w, 3) -> (f,) float64."""
    arr = np.asarray(clip, dtype=np.float64)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"expected a (f, h, w, 3) clip, got shape {arr.shape}")
    return arr.mean(axis=(1, 2)) @ np.asarray(BGR_LUMA, dtype=np.float64)


def luminance_change(clip: np.ndarray) -> np.ndarray:
    """Absolute change in whole-frame mean luminance between consecutive frames.

    Length f-1; element i is the change between frames i and i+1.
    """
    return np.abs(np.diff(luminance(clip)))


def find_cue(
    clip: np.ndarray, search_from: int = 0, search_to: int | None = None, min_ratio: float = 0.0
) -> int:
    """Index of the first frame at or after the t=0 cue.

    The cue is the largest whole-frame luminance change in
    [search_from, search_to); the returned index is the frame *after* that
    change, i.e. the first frame of the new scene. With min_ratio, that change
    must be at least min_ratio times every other change in the window (its
    direct neighbours excepted), or CueError: no clear cue.
    """
    changes = luminance_change(clip)
    if changes.size == 0:
        raise CueError("clip has fewer than two frames")
    stop = changes.size if search_to is None else min(search_to, changes.size)
    if search_from < 0 or search_from >= stop:
        raise CueError(f"empty search window [{search_from}, {stop}) over {changes.size} changes")
    window = changes[search_from:stop]
    if float(window.max()) <= 0.0:
        raise CueError("no luminance change at all in the search window: frozen or blank capture")
    i = int(np.argmax(window))
    rest = np.concatenate([window[: max(0, i - 1)], window[i + 2 :]])
    if min_ratio and rest.size and window[i] < min_ratio * rest.max():
        raise CueError(
            f"no clear cue in frames {search_from + 1}-{stop}: the largest change "
            f"{window[i]:.1f} is under {min_ratio:g}x the next {rest.max():.1f}"
        )
    return int(search_from + i + 1)


def crop_to_length(clip: np.ndarray, cue: int, n_frames: int, offset: int = 0) -> np.ndarray:
    """Slice exactly `n_frames` frames starting at `cue + offset`.

    Raises CueError if the recording does not extend far enough -- that means
    the margin was too small, and a short clip must never be silently padded
    into the model.
    """
    arr = np.asarray(clip)
    start = cue + offset
    end = start + n_frames
    if n_frames <= 0:
        raise ValueError("n_frames must be positive")
    if start < 0 or end > arr.shape[0]:
        raise CueError(
            f"cannot crop {n_frames} frames at {start}: recording has {arr.shape[0]} frames "
            "(increase the recorder margin)"
        )
    return arr[start:end]


def align_clip(
    clip: np.ndarray,
    n_frames: int,
    offset: int = 0,
    search_from: int = 0,
    search_to: int | None = None,
) -> tuple[np.ndarray, int]:
    """Locate the cue and return (cropped clip of exactly n_frames, cue index)."""
    cue = find_cue(clip, search_from=search_from, search_to=search_to)
    return crop_to_length(clip, cue, n_frames, offset), cue
