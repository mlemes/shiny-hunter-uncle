"""Focused developer tests for the offline replay fixtures and rig."""

from __future__ import annotations

import io
import wave

from PIL import Image

from replay.fixtures import make_bundle, make_jpeg, make_wav
from replay.rig import (
    InProcessUploader,
    ReplayController,
    ReplayRecorder,
    build_rig,
)
from shared.bundle import decode, encode

REACTIONS = "/reactions.get"
POST_MESSAGE = "/chat.postMessage"


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def test_make_jpeg_is_a_valid_image_of_the_requested_size():
    data = make_jpeg((12, 34, 56), size=(24, 18))
    assert data.startswith(b"\xff\xd8")
    with Image.open(io.BytesIO(data)) as image:
        assert image.format == "JPEG"
        assert image.size == (24, 18)


def test_make_wav_is_a_valid_riff_wave():
    data = make_wav(0.05)
    assert data.startswith(b"RIFF")
    assert data[8:12] == b"WAVE"
    with wave.open(io.BytesIO(data), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getnframes() == round(wav.getframerate() * 0.05)


def test_make_bundle_is_labelled_as_a_replay_and_round_trips():
    bundle = make_bundle(7, shiny=True)
    assert bundle.seq == 7
    assert bundle.meta == {"synthetic_shiny": True, "replay": True}
    assert bundle.frames and bundle.frames[0].startswith(b"\xff\xd8")
    assert bundle.audio_wav.startswith(b"RIFF")

    parsed = decode(encode(bundle))
    assert parsed.encounter_id == bundle.encounter_id
    assert parsed.meta == bundle.meta

    assert make_bundle(3).meta == {"synthetic_shiny": False, "replay": True}


# ---------------------------------------------------------------------------
# small rig pieces
# ---------------------------------------------------------------------------


def test_controller_and_recorder_are_deterministic():
    controller = ReplayController()
    controller.soft_reset()
    controller.soft_reset()
    assert controller.resets == 2

    recorder = ReplayRecorder({2})
    assert recorder.record(1).meta["synthetic_shiny"] is False
    assert recorder.record(2).meta["synthetic_shiny"] is True
    assert recorder.seqs == [1, 2]


def test_inprocess_uploader_fail_switch_raises():
    rig = build_rig(set())
    uploader = rig.uploader
    assert isinstance(uploader, InProcessUploader)

    uploader.fail = True
    try:
        uploader.post("/status", b"", {})
    except ConnectionError:
        pass
    else:  # pragma: no cover - the fail switch must raise
        raise AssertionError("InProcessUploader.fail did not raise")

    assert uploader.hunt is rig.hunt


# ---------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------


def test_e2e_50_encounters_shiny_at_25_holds_then_catches():
    rig = build_rig({25})

    verdict = rig.relay.run(max_iterations=50)

    assert verdict == "catch"
    # Seq 0..25 inclusive: the relay must stop resetting at the held encounter.
    assert rig.controller.resets == 26
    assert rig.recorder.seqs == list(range(26))
    assert rig.store.count() == 26
    assert rig.hunt.status() == "catch"

    urls = [call["url"] for call in rig.transport.calls]
    alert_index = next(
        i for i, url in enumerate(urls) if url.endswith(POST_MESSAGE)
    )
    reaction_index = next(i for i, url in enumerate(urls) if url.endswith(REACTIONS))
    assert alert_index < reaction_index

    # The alert itself carried exactly one external frame upload and the hub
    # did not leak creds.
    get_urls = [url for url in urls if url.endswith("files.getUploadURLExternal")]
    complete_urls = [
        url for url in urls if url.endswith("files.completeUploadExternal")
    ]
    assert len(get_urls) == 1
    assert len(complete_urls) == 1
    assert "https://uploads.slack.test/upload/file" in urls
    for call in rig.transport.calls:
        lowered = {key.lower() for key in call["headers"]}
        assert "authorization" not in lowered
        assert "cookie" not in lowered


def test_e2e_without_shiny_continues_for_the_full_budget():
    rig = build_rig(set())

    assert rig.relay.run(max_iterations=5) == "continue"
    assert rig.controller.resets == 5
    assert rig.store.count() == 5


def test_network_loss_never_resets_and_recovers_when_cleared():
    rig = build_rig(set())
    rig.uploader.fail = True
    resets_during_failures = []

    def sleep(_seconds):
        resets_during_failures.append(rig.controller.resets)
        if len(resets_during_failures) >= 3:
            rig.uploader.fail = False

    rig.relay.sleep = sleep

    assert rig.relay.run(max_iterations=1) == "continue"

    # Exactly one reset happened before the first upload attempt; every retry
    # while offline reused that same encounter and never reset again.
    assert rig.controller.resets == 1
    assert resets_during_failures == [1, 1, 1]
    assert rig.recorder.seqs == [0]

    attempts = [
        call for call in rig.uploader.calls if call["path"].endswith("/encounter")
    ]
    assert len(attempts) >= 4
    assert len({call["body"] for call in attempts}) == 1
    assert attempts[-1].get("status") == 200
