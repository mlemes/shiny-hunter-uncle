"""Focused tests for the public replay demo and its dispatch route."""

from __future__ import annotations

import threading

from sprite.app import dispatch
from sprite.demo import Demo
from sprite.judge import Verdict
from sprite.store import HuntStore

FRAME = b"\xff\xd8\xff\xe0demo-frame"
FRAME2 = b"\xff\xd8\xff\xe0demo-frame-2"


class FakeDetector:
    def __init__(self, alarm=True, score=0.9):
        self.alarm = alarm
        self.score = score
        self.evidence = []

    def judge(self, evidence):
        self.evidence.append(evidence)
        return Verdict(self.alarm, self.score, "test")


class FakeConfirmer:
    def __init__(self, shiny=True):
        self.shiny = shiny
        self.calls = []

    def confirm(self, frames):
        self.calls.append(list(frames))
        return type("Confirmation", (), {"shiny": self.shiny})()


class FakeUncle:
    def __init__(self, line="Demo uncle line"):
        self.line = line
        self.calls = []

    def commentary(self, stats, caught=False):
        self.calls.append((stats, caught))
        return self.line


class FakeSlack:
    def __init__(self, *, post_error=False, upload_error=False):
        self.post_error = post_error
        self.upload_error = upload_error
        self.posts = []
        self.uploads = []

    def post(self, text):
        if self.post_error:
            raise RuntimeError("slack down")
        self.posts.append(text)
        return "111.222"

    def upload(self, filename, data, comment):
        if self.upload_error:
            raise RuntimeError("upload down")
        self.uploads.append((filename, data, comment))


def build_demo(store=None, *, detector=None, confirmer=None, uncle=None,
               slack=None, frames=None, min_interval_s=600, clock=None):
    store = store if store is not None else HuntStore(":memory:")
    detector = detector if detector is not None else FakeDetector()
    confirmer = confirmer if confirmer is not None else FakeConfirmer()
    uncle = uncle if uncle is not None else FakeUncle()
    slack = slack if slack is not None else FakeSlack()
    frames = frames if frames is not None else [FRAME, FRAME2]
    kwargs = {"min_interval_s": min_interval_s}
    if clock is not None:
        kwargs["clock"] = clock
    return Demo(
        detector, confirmer, uncle, slack, store, frames, **kwargs
    ), store, detector, confirmer, uncle, slack


def test_confirmed_demo_posts_line_and_uploads_first_frame():
    demo, _, detector, confirmer, uncle, slack = build_demo()

    status, body = demo.run()

    assert status == 200
    assert body["demo"] is True
    assert body["alarm"] is True
    assert body["score"] == 0.9
    assert body["confirmed"] is True
    assert body["uncle_line"] == "Demo uncle line"
    assert body["slack_posted"] is True
    assert detector.evidence[0].frames == [FRAME, FRAME2]
    assert detector.evidence[0].audio_wav == b""
    assert confirmer.calls == [[FRAME, FRAME2]]
    assert uncle.calls and uncle.calls[0][0].alarms >= 1
    assert len(slack.posts) == 1
    assert slack.posts[0].startswith("DEMO")
    assert "Demo uncle line" in slack.posts[0]
    assert len(slack.uploads) == 1
    assert slack.uploads[0][1] == FRAME2  # last frame, not the dark first one


def test_no_alarm_still_posts_and_skips_confirm_and_upload():
    detector = FakeDetector(alarm=False, score=0.1)
    confirmer = FakeConfirmer()
    slack = FakeSlack()
    demo, _, _, _, _, _ = build_demo(
        detector=detector, confirmer=confirmer, slack=slack
    )

    status, body = demo.run()

    assert status == 200
    assert body["alarm"] is False
    assert body["score"] == 0.1
    assert body["confirmed"] is False
    assert body["uncle_line"] == ""
    assert body["slack_posted"] is True
    assert confirmer.calls == []
    assert slack.uploads == []
    assert len(slack.posts) == 1
    assert slack.posts[0].startswith("DEMO")
    assert "no shiny was confirmed" in slack.posts[0]


def test_alarm_not_confirmed_still_posts_no_shiny_message():
    confirmer = FakeConfirmer(shiny=False)
    slack = FakeSlack()
    demo, _, _, _, _, _ = build_demo(confirmer=confirmer, slack=slack)

    status, body = demo.run()

    assert status == 200
    assert body["alarm"] is True
    assert body["confirmed"] is False
    assert confirmer.calls
    assert slack.uploads == []
    assert "no shiny was confirmed" in slack.posts[0]


def test_rate_limit_persists_across_demo_instances_and_posts_nothing():
    now = [1000.0]
    demo, store, _, _, _, slack = build_demo(
        min_interval_s=600, clock=lambda: now[0]
    )
    assert demo.run()[0] == 200

    status, body = demo.run()
    assert status == 429
    assert body == {"error": "rate limited", "retry_after_s": 600}
    assert len(slack.posts) == 1

    second, _, _, _, _, second_slack = build_demo(
        store, min_interval_s=600, clock=lambda: now[0]
    )
    status, body = second.run()
    assert status == 429
    assert body["retry_after_s"] == 600
    assert second_slack.posts == []

    now[0] += 600
    assert second.run()[0] == 200
    assert len(second_slack.posts) == 1


def test_rate_limit_retry_after_is_positive_and_rounded_up():
    now = [1000.0]
    demo, _, _, _, _, _ = build_demo(
        min_interval_s=10, clock=lambda: now[0]
    )
    assert demo.run()[0] == 200
    now[0] += 9.5

    status, body = demo.run()
    assert status == 429
    assert body["retry_after_s"] == 1


def test_slack_post_failure_still_returns_200_and_false():
    slack = FakeSlack(post_error=True)
    demo, _, _, _, _, _ = build_demo(slack=slack)

    status, body = demo.run()

    assert status == 200
    assert body["slack_posted"] is False
    assert body["confirmed"] is True
    # The attachment is still attempted exactly once, and failures are safe.
    assert len(slack.uploads) == 1


def test_upload_failure_does_not_break_confirmed_demo():
    slack = FakeSlack(upload_error=True)
    demo, _, _, _, _, _ = build_demo(slack=slack)

    status, body = demo.run()

    assert status == 200
    assert body["slack_posted"] is True
    assert len(slack.posts) == 1


def test_demo_leaves_live_hunt_state_encounters_and_alerts_untouched():
    store = HuntStore(":memory:")
    store.set_state("state", "alarm_held")
    store.set_state("alert_ts", "999.000")
    store.set_state("alert_encounter_id", "live-enc")
    store.set_state("alert_seq", 7)
    store.set_state("alert_text", "live alert")
    store.set_state("alert_line", "live line")
    store.set_state("alert_uploaded", True)
    store.set_state("held_encounter_id", "live-enc")
    store.record_encounter("live-enc", 7, 900.0, True, 0.8)
    store.set_verdict("live-enc", "hold")

    before = {
        key: store.get_state(key)
        for key in (
            "state", "alert_ts", "alert_encounter_id", "alert_seq",
            "alert_text", "alert_line", "alert_uploaded", "held_encounter_id",
        )
    }
    demo, _, _, _, _, _ = build_demo(store)

    assert demo.run()[0] == 200

    assert store.count() == 1
    assert store.alarms() == 1
    assert store.seen("live-enc")["verdict"] == "hold"
    for key, value in before.items():
        assert store.get_state(key) == value


def test_run_is_locked_under_concurrent_requests():
    entered = threading.Event()
    release = threading.Event()

    class SlowDetector(FakeDetector):
        def judge(self, evidence):
            entered.set()
            release.wait(timeout=2)
            return super().judge(evidence)

    demo, _, _, _, _, slack = build_demo(detector=SlowDetector())
    results = []

    def call():
        results.append(demo.run()[0])

    first = threading.Thread(target=call)
    first.start()
    assert entered.wait(timeout=2)
    second = threading.Thread(target=call)
    second.start()
    release.set()
    first.join(timeout=2)
    second.join(timeout=2)

    assert sorted(results) == [200, 429]
    assert len(slack.posts) == 1


# ---------------------------------------------------------------------------
# HTTP dispatch
# ---------------------------------------------------------------------------


class StubDemo:
    def __init__(self):
        self.calls = 0

    def run(self):
        self.calls += 1
        return 200, {"demo": True, "slack_posted": True}


def test_dispatch_demo_is_unsigned_and_ignores_body():
    demo = StubDemo()
    assert dispatch(
        "POST", "/demo", {}, b"not signed and not json", object(), object(), demo
    ) == (200, {"demo": True, "slack_posted": True})
    assert demo.calls == 1


def test_dispatch_demo_methods_and_missing_configuration():
    demo = StubDemo()
    assert dispatch("GET", "/demo", {}, b"", None, None, demo)[0] == 404
    assert dispatch("PUT", "/demo", {}, b"", None, None, demo)[0] == 404
    assert dispatch("POST", "/demo", {}, b"", None, None, None) == (
        503,
        {"error": "demo not configured"},
    )
    assert demo.calls == 0


def test_demo_uploads_the_chosen_image_when_given(tmp_path):
    from sprite.demo import Demo
    from sprite.store import HuntStore

    class Det:
        def judge(self, ev):
            return type("V", (), {"alarm": True, "score": 0.9})()

    class Conf:
        def confirm(self, frames):
            return type("C", (), {"shiny": True, "reason": "gold"})()

    class Unc:
        def commentary(self, stats, caught=False):
            return "line"

    class Sl:
        def __init__(self):
            self.uploads = []

        def post(self, text):
            return "1.0"

        def upload(self, name, data, comment):
            self.uploads.append((name, data, comment))

    slack = Sl()
    still = b"\xff\xd8\xff\xe0hi-res-still"
    demo = Demo(Det(), Conf(), Unc(), slack, HuntStore(str(tmp_path / "h.sqlite")),
                [FRAME, FRAME2], image=still)
    assert demo.run()[0] == 200
    assert slack.uploads[0][1] == still
