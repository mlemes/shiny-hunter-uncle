"""Review fixes: neutral after a flee exception, capture failure stops the walk."""
import numpy as np
import pytest

from edge.walk import WalkController


class Pad:
    def __init__(self):
        self.neutrals = 0

    def neutral(self):
        self.neutrals += 1


class Feed:
    def __init__(self, error=None):
        self.error = error
        self.full = np.zeros((2, 2, 3), np.uint8)

    def count(self):
        return 0

    def get(self, i):
        return None

    def latest_full(self):
        return self.full


def make(feed, pad, **kw):
    return WalkController(pad, feed, [], in_battle=kw.pop("in_battle", lambda f: False),
                          flee=kw.pop("flee", lambda g: True), play_step=lambda s: None,
                          sleep=lambda s: None, **kw)


def test_flee_exception_neutralizes_pad():
    pad = Pad()

    def boom(grab):
        raise OSError("serial gone")

    c = make(Feed(), pad, in_battle=lambda f: True, flee=boom)
    with pytest.raises(OSError):
        c.soft_reset()
    assert pad.neutrals == 1


def test_capture_failure_stops_walk_and_neutralizes():
    pad = Pad()
    c = make(Feed(error="capture read failed"), pad)
    with pytest.raises(RuntimeError, match="capture failed"):
        c.soft_reset()
    assert pad.neutrals == 1


def test_video_tap_downscales_and_survives_writer_failure():
    from edge.live import VideoTap

    written = []

    class W:
        def write(self, f):
            written.append(f)

        def release(self):
            written.append("closed")

    seen = {}
    tap = VideoTap(
        "x.mp4",
        writer_factory=lambda p, fps, size: seen.update(p=p, fps=fps, size=size) or W(),
        resize=lambda frame, size: ("small", frame, size),
    )
    tap.write("f1")
    tap.write("f2")
    tap.close()
    assert seen == {"p": "x.mp4", "fps": 30.0, "size": (960, 540)}
    assert written == [("small", "f1", (960, 540)), ("small", "f2", (960, 540)), "closed"]
    assert tap.frames == 2

    logs = []

    class Bad:
        def write(self, f):
            raise OSError("disk full")

    bad = VideoTap("y.mp4", writer_factory=lambda *a: Bad(), resize=lambda f, s: f, log=logs.append)
    bad.write("a")
    bad.write("b")  # ignored after failure
    assert bad.failed and len(logs) == 1


def test_record_video_flag_parsed(monkeypatch):
    import edge.live as live

    captured = {}

    def fake_build(args):
        captured["rv"] = args.record_video
        raise SystemExit(0)

    monkeypatch.setattr(live, "build", fake_build)
    try:
        live.main(["--url", "http://x", "--record-video", "/tmp/a.mp4", "--log-dir", "/tmp/uncle-test-logs"])
    except SystemExit:
        pass
    assert captured["rv"] == "/tmp/a.mp4"
