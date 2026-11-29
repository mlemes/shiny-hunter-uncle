"""Offline tests for choosing the HDMI capture device."""

from __future__ import annotations

import pytest

from edge.live import choose_video_dev


def test_no_capture_nodes_raises():
    with pytest.raises(RuntimeError, match="no video capture device found"):
        choose_video_dev([])


def test_metadata_only_nodes_raise():
    nodes = [(0, "USB3 Video", 1), (1, "USB3 Video", 1)]
    with pytest.raises(RuntimeError, match="check the dongle and hub"):
        choose_video_dev(nodes)


def test_single_candidate_is_used_without_asking():
    asked = []
    lines = []
    dev = choose_video_dev(
        [(2, "USB3 Video", 1), (3, "USB3 Video", 0)],
        ask=lambda prompt: asked.append(prompt),
        out=lines.append,
    )
    assert dev == 3
    assert asked == []
    assert lines == ["using /dev/video3 (USB3 Video)"]


def test_two_candidates_are_listed_with_metadata_filtered():
    lines = []
    dev = choose_video_dev(
        [
            (0, "USB3 Video", 0),
            (1, "USB3 Video", 1),
            (4, "Other Cam", 0),
            (5, "Other Cam", 1),
        ],
        ask=lambda prompt: "2",
        out=lines.append,
    )
    assert dev == 4
    assert lines == ["  1) /dev/video0  USB3 Video", "  2) /dev/video4  Other Cam"]


def test_invalid_answers_are_asked_again():
    answers = iter(["", "0", "nope", "3", "1"])
    prompts = []
    lines = []

    def ask(prompt):
        prompts.append(prompt)
        return next(answers)

    dev = choose_video_dev(
        [(0, "A", 0), (2, "B", 0)],
        ask=ask,
        out=lines.append,
    )
    assert dev == 0
    assert prompts == ["Capture device [1-2]: "] * 5
