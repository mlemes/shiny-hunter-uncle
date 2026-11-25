from sprite.confirm import MAX_CONFIRM_FRAMES, select_frames


def test_short_clip_is_kept_whole():
    frames = [bytes([i]) for i in range(4)]
    assert select_frames(frames) == frames


def test_long_clip_is_sampled_from_the_second_half():
    frames = [i.to_bytes(2, "big") for i in range(152)]
    picked = select_frames(frames)
    idx = [int.from_bytes(f, "big") for f in picked]
    assert len(idx) == MAX_CONFIRM_FRAMES
    assert idx == sorted(idx) and idx[0] == 76 and idx[-1] == 151
