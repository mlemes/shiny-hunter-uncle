"""Capture-device primitives for the HDMI dongle.

Decision math lives in recorder.py / align.py / model.py / calibrate.py: the old
rolling-baseline detector (frame_diffs, is_anomalous, update_history,
check_shiny) was removed on 2026-09-21 when the per-pixel probabilistic detector
replaced it. Git history still has it.
"""

import glob
import os

# Capture device. UVC node numbers move around across reboots and replugs, so the
# device is resolved by name at call time. Set VIDEO_DEV to an int to pin it.
VIDEO_DEV: int | None = None  # None = auto-detect by CAPTURE_NAME
CAPTURE_NAME = "USB3 Video"  # substring of /sys/class/video4linux/videoN/name
V4L_SYSFS = "/sys/class/video4linux"


def pick_capture_node(nodes: list[tuple[int, str, int]], name_hint: str = CAPTURE_NAME) -> int:
    """Choose the video node number whose name contains name_hint and which is the
    function's capture node (sysfs `index` 0).

    nodes is a list of (node_number, sysfs_name, sysfs_index). A UVC capture dongle
    exposes two nodes with an identical name: index 0 is the video stream and index 1
    is the metadata stream, which yields no frames. Pure, so it is unit-testable.
    """
    matches = [n for n, name, index in nodes if name_hint in name and index == 0]
    if not matches:
        names = sorted({name for _, name, _ in nodes})
        raise RuntimeError(f"no capture device matching {name_hint!r}; found names: {names}")
    return min(matches)


def _scan_video_nodes(sysfs_root: str = V4L_SYSFS) -> list[tuple[int, str, int]]:
    """Read (node_number, name, index) for every /dev/videoN the kernel exposes."""
    nodes = []
    for path in sorted(glob.glob(os.path.join(sysfs_root, "video*"))):
        node = int(os.path.basename(path).removeprefix("video"))
        try:
            with open(os.path.join(path, "name")) as f:
                name = f.read().strip()
            with open(os.path.join(path, "index")) as f:
                index = int(f.read().strip())
        except OSError:
            continue
        nodes.append((node, name, index))
    return nodes


def resolve_video_dev() -> int:
    """The /dev/videoN number to capture from: VIDEO_DEV if pinned, else auto-detected."""
    if VIDEO_DEV is not None:
        return VIDEO_DEV
    return pick_capture_node(_scan_video_nodes())
