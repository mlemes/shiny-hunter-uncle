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
