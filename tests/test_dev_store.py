"""Focused helper tests for the persisted hunt start time."""

from __future__ import annotations

from sprite.store import HuntStore


def test_started_at_is_captured_at_construction_and_persisted(tmp_path, monkeypatch):
    path = tmp_path / "hunt.sqlite"
    monkeypatch.setattr("sprite.store.time.time", lambda: 12345.75)

    store = HuntStore(str(path))
    # Persisted immediately, before anyone asks for it.
    assert store.get_state("started_at") == 12345.75
    store.record_encounter("enc-1", 1, 1000.0, False, 0.1)
    store.record_encounter("enc-2", 2, 2000.0, True, 0.9)

    assert store.started_at() == 12345.75
    assert store.started_at() != 1000.0

    # Repeated calls return the identical value, even if the clock moves.
    monkeypatch.setattr("sprite.store.time.time", lambda: 99999.0)
    assert store.started_at() == 12345.75
    assert store.count() == 2
    store.close()


def test_started_at_survives_file_reopen_without_time_changing(tmp_path, monkeypatch):
    path = tmp_path / "hunt.sqlite"
    monkeypatch.setattr("sprite.store.time.time", lambda: 5000.125)

    store = HuntStore(str(path))
    store.record_encounter("enc-1", 1, 1.0, False, 0.0)
    first = store.started_at()
    assert first == 5000.125
    store.close()

    monkeypatch.setattr("sprite.store.time.time", lambda: 7000.5)
    reopened = HuntStore(str(path))
    # The constructor kept the persisted value instead of re-stamping it.
    assert reopened.get_state("started_at") == first
    assert reopened.started_at() == first
    assert reopened.started_at() == first
    assert reopened.count() == 1
    reopened.close()


def test_started_at_for_memory_store_is_stable_and_does_not_use_encounter_ts(
    monkeypatch,
):
    monkeypatch.setattr("sprite.store.time.time", lambda: 42.25)
    store = HuntStore(":memory:")
    assert store.get_state("started_at") == 42.25
    store.record_encounter("enc-1", 1, 1.0, False, 0.0)

    value = store.started_at()
    assert isinstance(value, float)
    assert value == 42.25
    assert store.started_at() == value
    store.close()
