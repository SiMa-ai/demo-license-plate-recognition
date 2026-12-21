"""Read evenly spaced RGB frames from the LPR media clips and still images."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# Calibration and evaluation media: video clips (*.webm, *.ogv, *.mp4) in $LPR_MEDIA_DIR and still images
# in $LPR_MEDIA_DIR/stills/*.jpg (default: ./media). See README.md for the clips used.
MEDIA_DIR = Path(os.environ.get("LPR_MEDIA_DIR", "media"))
MEDIA = sorted(str(p) for ext in ("*.webm", "*.ogv", "*.mp4") for p in MEDIA_DIR.glob(ext))
STILLS = sorted(str(p) for p in (MEDIA_DIR / "stills").glob("*.jpg"))


def video_frames(path: str, count: int, offset: float = 0.0):
    """Yield (index, RGB frame) for `count` frames evenly spaced over the clip (offset in [0,1) shifts the grid
    by a fraction of the spacing, so calibration and evaluation can use disjoint frames). Reads sequentially."""
    import cv2

    cap = cv2.VideoCapture(path)
    total = 0
    while cap.grab():
        total += 1
    cap.release()
    step = total / count
    wanted = sorted({min(total - 1, int((i + offset) * step)) for i in range(count)})
    cap = cv2.VideoCapture(path)
    index, pointer = 0, 0
    while pointer < len(wanted) and cap.grab():
        if index == wanted[pointer]:
            ok, bgr = cap.retrieve()
            if ok:
                yield index, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pointer += 1
        index += 1
    cap.release()


def still(path: str) -> np.ndarray:
    import cv2

    bgr = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError(f"cannot read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def name(path: str, index: int | None = None) -> str:
    return Path(path).stem + (f"#{index}" if index is not None else "")
