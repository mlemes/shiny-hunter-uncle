"""Per-frame, per-channel histogram detector (H2): features, reference, scoring, stop rule.

A shiny moves colour mass wherever the body is on screen, so each frame t is reduced to one
256-level histogram per chroma channel c (B-G, R-G, B-R), with pixel position dropped. A test
clip is compared with a **reference**: the mean CDF of at least 4 warm-up clips recorded in the
*same session* (the capture chain can change between sessions; docs/MODEL_HISTORY.md "H1b").

Score of test frame t: W1 = sum_v |CDF_test(t, c, v) - CDF_ref(t', c, v)| in levels for channel c
of the chroma feature, minimised over reference frames t' = t-2..t+2; standardised
z = (W1 - mu[t, c]) / sd[t, c] with mu/sd from calibration (calibrate.py); the frame score is
the max over channels. A clip is shiny when the score stays above s* for at least m consecutive
frames.

Every function works on histograms, not clips: a window histogram is (T+4, 3, 256), about
1.8 MB against 52 MB for the clip, and each clip is histogrammed once (`window_hist`).
The window is the T frames at cue+OFFSET plus PAD frames on each side, so the +-2 matching
always has 5 candidates. Pure numpy + stdlib (align is pure numpy too).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from switchbot.detectors import align

T = 300  # default frames scored (target.py sets each target's): the Arceus intro before the cut
OFFSET = -300  # default first scored frame relative to the cue (align.find_cue)
PAD = 2  # frames matched on each side (+-2)
LEVELS = 256
K_REF = 4  # warm-up clips in a reference (minimum)
FEATURE = "chroma1"  # per-pixel [B-G, R-G, B-R] clipped to [-128, 127] + 128
SD_FLOOR_REL = 0.5  # sd floored per channel at 0.5 x its median over t ...
# ... and at 0.08 levels. Raised from 0.0069 on 2026-09-23: in session 20260923_181547 a
# clean attempt differed by 0.3-0.6 levels on fast speed-line frames (sd on the old floor)
# and fired with a run of 24. Measurements: docs/MODEL.md "Why the sd floor is 0.08".
SD_FLOOR_ABS = 0.08
# The target of a calibration saved before calibrations named their target (2026-09-26).
LEGACY_TARGET = "bdsp_arceus"
# Distance of a frame to the reference: "w1" sums |CDF_test - CDF_ref| over levels; "wz"
# first divides each level by the sd of the clean CDF at that level (level_sd), so stable
# levels weigh more than noisy ones (online.py). A calibration names its metric.
METRICS = ("w1", "wz")
# wz floors, from explore/online_replay.py on 2026-10-02 (docs/model/MODEL.md "Online model"):
# the per-level CDF sd floor (about 58 of 57,600 px; of 1e-4 to 2e-3, it gave the fewest alarms
# and the lowest max peak), and SD_FLOOR_ABS scaled by the median null sd ratio wz / w1.
LEVEL_SD_FLOOR = 1e-3
SD_FLOOR_ABS_WZ = 9.56


def clip_hist(clip: np.ndarray) -> np.ndarray:
    """(n, 3, 256) int64 per-frame, per-channel level counts of an (n, h, w, 3) uint8 clip."""
    arr = np.asarray(clip)
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"expected an (n, h, w, 3) uint8 clip, got {arr.shape} {arr.dtype}")
    n = arr.shape[0]
    base = np.arange(n, dtype=np.int64)[:, None] * LEVELS
    out = np.empty((n, 3, LEVELS), dtype=np.int64)
    for c in range(3):
        vals = arr[..., c].reshape(n, -1)
        out[:, c] = np.bincount((base + vals).ravel(), minlength=n * LEVELS).reshape(n, LEVELS)
    return out


def chroma(clip: np.ndarray) -> np.ndarray:
    """(n, h, w, 3) uint8 chroma [B-G, R-G, B-R] clipped to [-128, 127] then shifted by +128."""
    arr = np.asarray(clip)
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"expected an (n, h, w, 3) uint8 clip, got {arr.shape} {arr.dtype}")
    b = arr[..., 0].astype(np.int16)
    g = arr[..., 1].astype(np.int16)
    r = arr[..., 2].astype(np.int16)
    out = np.empty_like(arr)
    out[..., 0] = (np.clip(b - g, -128, 127) + 128).astype(np.uint8)
    out[..., 1] = (np.clip(r - g, -128, 127) + 128).astype(np.uint8)
    out[..., 2] = (np.clip(b - r, -128, 127) + 128).astype(np.uint8)
    return out


def chroma_hist(clip: np.ndarray) -> np.ndarray:
    """(n, 3, 256) int64 per-frame chroma level counts of an (n, h, w, 3) uint8 clip."""
    return clip_hist(chroma(clip))


def window_hist(
    recording: np.ndarray, t: int = T, offset: int = OFFSET, cue: int | None = None
) -> np.ndarray:
    """(t+4, 3, 256) histogram of the padded scoring window of a raw recording.

    Finds the cue (whole clip) unless it is given, crops t + 2*PAD frames starting at
    cue + offset - PAD (raises align.CueError if the recording is too short) and histograms
    them.
    """
    cue = align.find_cue(recording) if cue is None else cue
    return chroma_hist(align.crop_to_length(recording, cue, t + 2 * PAD, offset - PAD))


def check_window(hist: np.ndarray, t: int | None = None) -> None:
    """Raise ValueError unless hist is a padded window histogram (t+4, 3, 256)."""
    shape = np.shape(hist)
    if len(shape) != 3 or shape[1:] != (3, LEVELS) or shape[0] <= 2 * PAD:
        raise ValueError(f"expected a (t+{2 * PAD}, 3, {LEVELS}) window histogram, got {shape}")
    if t is not None and shape[0] != t + 2 * PAD:
        raise ValueError(f"window histogram has {shape[0]} frames, expected {t + 2 * PAD}")


def to_cdf(hist: np.ndarray) -> np.ndarray:
    """Normalised cumulative distribution along the last (level) axis, float64."""
    h = np.asarray(hist, dtype=np.float64)
    total = h.sum(axis=-1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("histogram has an all-zero row: no pixels counted in some frame/channel")
    return np.cumsum(h, axis=-1) / total


def w1_matched(
    hist: np.ndarray, ref_cdf: np.ndarray, level_sd: np.ndarray | None = None
) -> np.ndarray:
    """(T, 3) W1 in levels of each centre frame of a padded window to the reference.

    hist is (T+4, 3, 256); only its centre T frames are scored. ref_cdf is (T+4, 3, 256);
    test frame t is compared with reference frames t..t+4 (= t-2..t+2) and the min is kept.
    With level_sd (T+4, 3, 256, see level_sd()), each |CDF difference| is divided by the sd
    of the matched reference frame and level first: the "wz" metric.
    """
    check_window(hist)
    if np.shape(ref_cdf) != np.shape(hist):
        raise ValueError(f"reference {np.shape(ref_cdf)} does not match window {np.shape(hist)}")
    if level_sd is not None and np.shape(level_sd) != np.shape(hist):
        raise ValueError(f"level sd {np.shape(level_sd)} does not match window {np.shape(hist)}")
    cdf = to_cdf(np.asarray(hist)[PAD:-PAD])
    n = len(cdf)
    w = np.ones(np.shape(hist)) if level_sd is None else 1.0 / np.asarray(level_sd)
    return np.min(
        [
            (np.abs(cdf - ref_cdf[k : k + n]) * w[k : k + n]).sum(axis=-1)
            for k in range(2 * PAD + 1)
        ],
        axis=0,
    )


def floor_sd(sd: np.ndarray, metric: str = "w1") -> np.ndarray:
    """sd (T, 3) floored per channel at max(SD_FLOOR_REL x median over t, the metric's
    absolute floor: SD_FLOOR_ABS for w1, SD_FLOOR_ABS_WZ for wz)."""
    floor_abs = SD_FLOOR_ABS_WZ if metric == "wz" else SD_FLOOR_ABS
    return np.maximum(sd, np.maximum(SD_FLOOR_REL * np.median(sd, axis=0), floor_abs))


def predictive(sd: np.ndarray, n: int) -> np.ndarray:
    """sd of one new observation when the mean it is compared with comes from n others:
    the observation's own spread plus the mean's, sd x sqrt(1 + 1/n)."""
    return np.asarray(sd) * np.sqrt(1.0 + 1.0 / n)


def level_sd(var: np.ndarray, n_ref: int) -> np.ndarray:
    """(T+4, 3, 256) wz weights' sd: predictive sd of a clean CDF against an n_ref-clip mean,
    from the per-level CDF variance var, floored at LEVEL_SD_FLOOR."""
    return np.maximum(predictive(np.sqrt(var), n_ref), LEVEL_SD_FLOOR)


@dataclass(frozen=True, eq=False)
class Reference:
    """Mean CDF (T+4, 3, 256) across chroma channels of a session's warm-up windows.

    m2: sum of squared deviations of the clip CDFs from that mean (Welford), for the
    per-level variance m2 / (n_clips - 1). None in references saved before 2026-10-01.
    """

    cdf: np.ndarray
    n_clips: int
    m2: np.ndarray | None = None

    @classmethod
    def from_hists(cls, hists: list[np.ndarray], min_clips: int = K_REF) -> Reference:
        """Reference from >= min_clips window histograms of the same session."""
        if len(hists) < min_clips:
            raise ValueError(f"a reference needs >= {min_clips} warm-up clips, got {len(hists)}")
        for h in hists:
            check_window(h, np.shape(hists[0])[0] - 2 * PAD)
        cdfs = np.stack([to_cdf(h) for h in hists])
        mean = cdfs.mean(axis=0)
        return cls(mean, len(hists), ((cdfs - mean) ** 2).sum(axis=0))

    def save(self, path: str | os.PathLike) -> str:
        """Write an .npz and return its real path (numpy appends .npz if missing)."""
        extra = {} if self.m2 is None else {"m2": self.m2}
        return _savez(path, cdf=self.cdf, n_clips=self.n_clips, **extra)

    @classmethod
    def load(cls, path: str | os.PathLike) -> Reference:
        """Read a saved reference; m2 stays None for files written before 2026-10-01."""
        with np.load(os.fspath(path), allow_pickle=False) as f:
            return cls(f["cdf"], int(f["n_clips"]), f["m2"] if "m2" in f.files else None)


@dataclass(frozen=True, eq=False)
class Calibration:
    """Constants carried from the calibration session to every hunting session.

    mu, sd: (T, 3) mean and floored sd of the null W1 per (t, c) for each chroma channel.
    s_star, m: the stop rule. The rest is evidence: s_star_empirical (the raw null quantile),
    worst_run (longest null run above s*), m_min (the floor applied), quantile, n_clips,
    k_ref, z_median (the median null frame score, for the drift monitor in
    calibrate.screen_warmups), feature (detector feature name, default "chroma1"), and target
    (the target id, target.py).

    metric: "w1" (default, and every calibration saved before 2026-10-01) or "wz"
    (METRICS). level_var: wz only, the (T+4, 3, 256) per-level CDF variance of the
    calibration clips, the prior that online.OnlineModel pools with the session's.
    """

    mu: np.ndarray
    sd: np.ndarray
    s_star: float
    m: int
    s_star_empirical: float
    worst_run: int
    m_min: int
    quantile: float
    n_clips: int
    k_ref: int
    z_median: float
    feature: str = FEATURE
    target: str = LEGACY_TARGET
    metric: str = "w1"
    level_var: np.ndarray | None = None

    @property
    def t(self) -> int:
        """The window length T (frames per attempt), taken from mu's first dimension."""
        return int(self.mu.shape[0])

    def save(self, path: str | os.PathLike) -> str:
        """Write an .npz and return its real path (numpy appends .npz if missing)."""
        fields = {f: getattr(self, f) for f in self.__dataclass_fields__}
        return _savez(path, **{k: v for k, v in fields.items() if v is not None})

    @classmethod
    def load(cls, path: str | os.PathLike) -> Calibration:
        """Read a saved calibration, defaulting fields missing from older files (legacy
        feature "bgr", LEGACY_TARGET, metric "w1", level_var None) and coercing ints/floats."""
        with np.load(os.fspath(path), allow_pickle=False) as f:
            v = {k: f[k] for k in f.files}
        ints = ("m", "worst_run", "m_min", "n_clips", "k_ref")
        floats = ("s_star", "s_star_empirical", "quantile", "z_median")
        return cls(
            mu=v["mu"],
            sd=v["sd"],
            **{k: int(v[k]) for k in ints},
            **{k: float(v[k]) for k in floats},
            feature=str(v["feature"]) if "feature" in v else "bgr",
            target=str(v["target"]) if "target" in v else LEGACY_TARGET,
            metric=str(v["metric"]) if "metric" in v else "w1",
            level_var=v.get("level_var"),
        )


def _savez(path: str | os.PathLike, **arrays) -> str:
    """np.savez after making the parent directory; return the real path (with .npz added)."""
    path = os.fspath(path)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    np.savez(path, **arrays)
    return path if path.endswith(".npz") else path + ".npz"


def z_scores(
    hist: np.ndarray,
    ref_cdf: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    level_sd: np.ndarray | None = None,
) -> np.ndarray:
    """(T,) frame scores: max over channels of (distance - mu) / sd (w1_matched)."""
    return ((w1_matched(hist, ref_cdf, level_sd) - mu) / sd).max(axis=1)


def frame_metrics(
    hist: np.ndarray, reference: Reference, cal: Calibration
) -> tuple[np.ndarray, np.ndarray]:
    """(w1, z) of a padded window histogram (T+4, 3, 256): W1 in levels (T, 3), scores (T,)."""
    check_window(hist, cal.t)
    w1 = w1_matched(hist, reference.cdf)
    return w1, ((w1 - cal.mu) / cal.sd).max(axis=1)


def score(hist: np.ndarray, reference: Reference, cal: Calibration) -> np.ndarray:
    """(T,) per-frame scores of a padded window histogram (T+4, 3, 256)."""
    return frame_metrics(hist, reference, cal)[1]


def longest_run(scores: np.ndarray, threshold: float) -> int:
    """Length of the longest run of consecutive scores strictly above threshold."""
    above = np.concatenate([[0], (np.asarray(scores) > threshold).astype(np.int8), [0]])
    edges = np.diff(above)
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int((ends - starts).max()) if starts.size else 0


def is_shiny(scores: np.ndarray, cal: Calibration) -> bool:
    """Stop rule: the score stays above s* for at least m consecutive frames."""
    return longest_run(scores, cal.s_star) >= cal.m
