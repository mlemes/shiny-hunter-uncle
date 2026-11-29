"""Live hardware glue for the shiny hunt at home.

Everything that touches the HDMI dongle or the Pico is imported lazily inside
functions, so this module can be imported (and its small helpers tested) on a
machine with neither cv2 nor the prior ``switchbot`` project installed.

Run the live hunt with::

    SHINY_PRIOR=<switch-shiny-hunt checkout> UNCLE_HMAC_SECRET=... UNCLE_URL=... \
        <switch-shiny-hunt>/.venv/bin/python -m edge.live
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from edge.relay import HttpUploader, Relay, format_log
from edge.walk import ClipRecorder, FrameFeed, WalkController

__all__ = [
    "read_secret",
    "choose_video_dev",
    "CvFeed",
    "VideoTap",
    "encode_jpeg",
    "build",
    "main",
]

SECRET_ENV = "UNCLE_HMAC_SECRET"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRIOR = str(REPO_ROOT / "vendor" / "switch-shiny-hunt")
TARGET = "bdsp_gastly"
RING_SIZE = 600
DOWN_FACTOR = 4
CAPTURE_W, CAPTURE_H = 1280, 720
WARMUP_FRAMES = 5
SETTLE_FRAMES = 30


def _log_pc(message: str) -> None:
    """Print one timestamped PC-side edge log line."""
    print(format_log("PC", message), flush=True)


def read_secret(env=os.environ) -> bytes:
    """Read the HMAC secret from ``UNCLE_HMAC_SECRET`` or fail without echoing it."""
    value = env.get(SECRET_ENV)
    if not value:
        raise SystemExit(f"{SECRET_ENV} is not set")
    if isinstance(value, bytes):
        return value
    return str(value).encode("utf-8")


def choose_video_dev(nodes, *, ask=input, out=print) -> int:
    """Pick a frame-producing V4L2 node from ``_scan_video_nodes()`` results.

    Only nodes whose sysfs index is 0 can deliver frames; index 1 is the UVC
    metadata node.  A single candidate is used without prompting, otherwise the
    user chooses from a numbered list.
    """
    candidates = [(node, name) for node, name, index in nodes if index == 0]
    if not candidates:
        raise RuntimeError(
            "no video capture device found (ls /dev/video*); check the dongle and hub"
        )
    if len(candidates) == 1:
        node, name = candidates[0]
        out(f"using /dev/video{node} ({name})")
        return node

    for position, (node, name) in enumerate(candidates, start=1):
        out(f"  {position}) /dev/video{node}  {name}")
    while True:
        answer = ask(f"Capture device [1-{len(candidates)}]: ")
        try:
            position = int(str(answer).strip())
        except (TypeError, ValueError):
            continue
        if 1 <= position <= len(candidates):
            return candidates[position - 1][0]


RECORD_SIZE = (960, 540)
RECORD_FPS = 30.0


class VideoTap:
    """Optional side recording of the frames the feed already reads.

    Frames are downscaled and written to an mp4.  A failing writer disables the
    tap (and is logged once); it must never stop the hunt.  ``writer_factory``
    and ``resize`` are injectable so tests need no OpenCV.
    """

    def __init__(self, path, *, size=RECORD_SIZE, fps=RECORD_FPS,
                 writer_factory=None, resize=None, log=print):
        self.path = str(path)
        self.size = tuple(size)
        self.fps = float(fps)
        self._factory = writer_factory
        self._resize = resize
        self._log = log
        self._writer = None
        self.frames = 0
        self.failed = False

    def _open(self):
        if self._factory is not None:
            return self._factory(self.path, self.fps, self.size)
        import cv2

        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        return cv2.VideoWriter(
            self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size
        )

    def write(self, frame) -> None:
        if self.failed:
            return
        try:
            if self._writer is None:
                self._writer = self._open()
            if self._resize is not None:
                small = self._resize(frame, self.size)
            else:
                import cv2

                small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
            self._writer.write(small)
            self.frames += 1
        except Exception as exc:
            self.failed = True
            self._log(f"video tap: {exc}; recording stopped")

    def close(self) -> None:
        writer, self._writer = self._writer, None
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass


class CvFeed(FrameFeed):
    """A continuously captured HDMI feed with full and downsampled frames.

    The newest 720p frame is kept for the battle detector and the last
    ``RING_SIZE`` 180x320 frames are kept for clip recording.  A capture read
    failure is logged, remembered, and stops ``count()`` from advancing: the
    walker then times out rather than acting on stale video.
    """

    def __init__(self, dev: int | None = None, *, log=print, tap: "VideoTap | None" = None):
        self._tap = tap
        self._dev = dev
        self._log = log
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap = None
        self._latest = None
        self._frames: collections.deque[tuple[int, object]] = collections.deque(
            maxlen=RING_SIZE
        )
        self._count = 0
        self._error: str | None = None

    # ------------------------------------------------------------------
    # FrameFeed protocol
    # ------------------------------------------------------------------
    def count(self) -> int:
        with self._lock:
            return self._count

    def get(self, i: int):
        with self._lock:
            for index, frame in self._frames:
                if index == i:
                    return frame
        return None

    def latest_full(self):
        with self._lock:
            return self._latest

    @property
    def error(self):
        """The capture failure that stopped the reader, if any."""
        with self._lock:
            return self._error

    # ------------------------------------------------------------------
    # Capture lifecycle
    # ------------------------------------------------------------------
    def _open(self):
        import cv2
        from switchbot.capture.vision import resolve_video_dev

        dev = self._dev if self._dev is not None else resolve_video_dev()
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"could not open capture device /dev/video{dev}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_H)
        for _ in range(WARMUP_FRAMES):
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                raise RuntimeError("capture read failed during warm-up")
        return cap

    def start(self) -> None:
        if self._thread is not None:
            return
        cap = self._open()
        self._cap = cap
        self._stop.clear()
        with self._lock:
            self._error = None
        thread = threading.Thread(target=self._reader, name="cv-feed", daemon=True)
        self._thread = thread
        thread.start()
        # Exposure settles over the first frames; a flash detector must not
        # see that as a battle.  Wait for a second of video before returning.
        deadline = time.monotonic() + 5.0
        while self.count() < SETTLE_FRAMES and time.monotonic() < deadline:
            time.sleep(0.02)
        if self.error or self.count() < SETTLE_FRAMES:
            reason = self.error or "capture did not settle"
            self.stop()
            raise RuntimeError(f"capture not usable: {reason}")

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if self._tap is not None:
            self._tap.close()

    def _reader(self) -> None:
        from switchbot.capture.recorder import downsample

        cap = self._cap
        while not self._stop.is_set():
            try:
                ok, frame = cap.read()
            except Exception as exc:  # pragma: no cover - hardware dependent
                self._fail(f"capture read raised: {exc}")
                return
            if not ok or frame is None:
                self._fail("capture read failed")
                return

            try:
                small = downsample(frame, DOWN_FACTOR)
            except Exception as exc:  # pragma: no cover - geometry mismatch
                self._fail(f"downsample failed: {exc}")
                return

            if self._tap is not None:
                self._tap.write(frame)

            with self._lock:
                index = self._count
                self._latest = frame
                self._frames.append((index, small))
                self._count = index + 1

    def _fail(self, message: str) -> None:
        with self._lock:
            self._error = message
        self._log(f"cv-feed: {message}; capture stopped")


def encode_jpeg(frame) -> bytes:
    """Encode one BGR frame as a quality-85 JPEG."""
    import cv2

    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buffer.tobytes()


@dataclass
class LiveEdge:
    """The wired objects the live loop needs (kept inspectable for tests)."""

    relay: Relay
    controller: WalkController
    recorder: ClipRecorder
    pad: object
    feed: CvFeed


class _Logged:
    """Delegate that prints the traceback of a failing call before re-raising.

    The relay swallows controller/recorder errors (it must never reset after a
    failure), so without this a stuck hunt looks silent.
    """

    def __init__(self, inner, name: str):
        self._inner = inner
        self._name = name

    def __getattr__(self, attr):
        return getattr(self._inner, attr)

    def __call__(self, *args, **kwargs):  # pragma: no cover - thin wrapper
        raise TypeError("use the named method")

    def _wrap(self, *args, **kwargs):
        import traceback

        try:
            result = getattr(self._inner, self._name)(*args, **kwargs)
            _save_samples(result)
            return result
        except Exception as exc:
            _log_pc(f"error: {self._name} failed: {exc}")
            traceback.print_exc()
            raise


CLIP_DIR: Path | None = None


def _save_samples(bundle) -> None:
    """Keep a few frames of each recorded encounter for the demo/debugging."""
    frames = getattr(bundle, "frames", None)
    if CLIP_DIR is None or not frames:
        return
    try:
        CLIP_DIR.mkdir(parents=True, exist_ok=True)
        for k in (0, 40, 80, 120, len(frames) - 1):
            if 0 <= k < len(frames):
                (CLIP_DIR / f"{bundle.encounter_id}_{k:03d}.jpg").write_bytes(frames[k])
    except OSError:
        pass


def _install_logged(obj: _Logged) -> _Logged:
    setattr(obj, obj._name, obj._wrap)
    return obj


def _prior_path() -> str:
    return os.environ.get("SHINY_PRIOR", DEFAULT_PRIOR)


def build(args) -> LiveEdge:
    """Wire the real pad, capture feed, walker, recorder, uploader and relay."""
    prior = _prior_path()
    if prior not in sys.path:
        sys.path.insert(0, prior)

    from switchbot.control.controller import SwitchController
    from switchbot.control.steps import load_steps, play
    from switchbot.detectors.menu_cue import battle_started, load_profile, text_box_open
    from switchbot.methods.menu_flee import flee_by_cue

    target_dir = Path(prior) / "targets" / TARGET
    steps = load_steps(target_dir / "buttons.csv")
    profile = load_profile(Path(prior) / "games" / "bdsp.json")

    url = args.url or os.environ.get("UNCLE_URL")
    if not url:
        raise SystemExit("--url or UNCLE_URL is required")

    dev = getattr(args, "video_dev", None)
    if dev is None:
        from switchbot.capture.vision import _scan_video_nodes

        dev = choose_video_dev(_scan_video_nodes())

    pad = None
    feed = None
    try:
        pad = SwitchController(source="hunt")
        record = getattr(args, "record_video", None)
        feed = CvFeed(
            dev,
            log=_log_pc,
            tap=VideoTap(record, log=_log_pc) if record else None,
        )
        feed.start()

        controller = WalkController(
            pad,
            feed,
            steps,
            in_battle=lambda frame: battle_started(frame, profile)
            or text_box_open(frame, profile),
            flee=lambda grab: flee_by_cue(pad, grab, profile),
            play_step=lambda step: play(pad, (step,)),
        )
        recorder = ClipRecorder(
            controller,
            feed,
            encode=encode_jpeg,
            target=TARGET,
        )
        uploader = HttpUploader(url, timeout=120)
        relay = Relay(
            _install_logged(_Logged(controller, "soft_reset")),
            _install_logged(_Logged(recorder, "record")),
            uploader,
            read_secret(),
            poll_interval=5,
            max_hold_s=getattr(args, "max_hold_s", 600),
        )
        return LiveEdge(
            relay=relay,
            controller=controller,
            recorder=recorder,
            pad=pad,
            feed=feed,
        )
    except BaseException:
        if feed is not None:
            try:
                feed.stop()
            except Exception:
                pass
        if pad is not None:
            try:
                pad.close()
            except Exception:
                pass
        raise


def _append_line(handle, line: str) -> None:
    if handle is not None:
        handle.write(line + "\n")
        handle.flush()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Live shiny hunt edge loop")
    parser.add_argument("--url", default=os.environ.get("UNCLE_URL"), help="Sprite base URL")
    parser.add_argument("--max-encounters", type=int, default=10)
    parser.add_argument("--max-hold-s", type=float, default=600.0)
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument(
        "--video-dev",
        type=int,
        default=None,
        metavar="N",
        help="capture device number to use (default: list and ask)",
    )
    parser.add_argument(
        "--record-video",
        default=None,
        metavar="PATH",
        help="also save the HDMI feed (downscaled to 960x540) to this mp4",
    )
    args = parser.parse_args(argv)

    if not args.url:
        parser.error("--url or UNCLE_URL is required")

    global CLIP_DIR
    CLIP_DIR = Path(args.log_dir) / "clips"
    log_path = Path(args.log_dir) / "hunt.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("a", encoding="utf-8")

    edge = None
    consecutive_holds = 0
    limit = max(0, int(args.max_encounters))
    try:
        edge = build(args)
        feed = getattr(edge, "feed", None)
        dev = getattr(feed, "_dev", getattr(args, "video_dev", None))
        _log_pc(
            f"start: Sprite {args.url} capture=/dev/video{dev} "
            f"max encounters={limit}"
        )
        for n in range(1, limit + 1):
            started = time.monotonic()
            try:
                verdict = edge.relay.run(max_iterations=1)
            except Exception as exc:
                elapsed = time.monotonic() - started
                cue = getattr(edge.controller, "cue_index", None)
                line = f"enc={n} verdict=error seconds={elapsed:.2f} cue_index={cue}"
                print(line)
                _append_line(log_handle, line)
                _log_pc(f"error: {exc}")
                print(f"enc={n} error: {exc}")
                _append_line(log_handle, f"enc={n} error: {exc}")
                break

            elapsed = time.monotonic() - started
            cue = getattr(edge.controller, "cue_index", None)
            line = f"enc={n} verdict={verdict} seconds={elapsed:.2f} cue_index={cue}"
            print(line)
            _append_line(log_handle, line)
            _log_pc(f"encounter {n} total {elapsed:.1f} s -> {verdict}")

            if verdict == "hold":
                consecutive_holds += 1
            else:
                consecutive_holds = 0

            # A "hold" already means the relay waited out max_hold_s without a
            # trusted verdict.  Never walk again or reset in that state.
            if verdict in ("hold", "catch") or consecutive_holds >= 2:
                break
    finally:
        if edge is not None:
            try:
                edge.pad.neutral()
            except Exception:
                pass
            try:
                edge.pad.close()
            except Exception:
                pass
            try:
                edge.feed.stop()
            except Exception:
                pass
        log_handle.close()
    return 0


if __name__ == "__main__":
    main()
