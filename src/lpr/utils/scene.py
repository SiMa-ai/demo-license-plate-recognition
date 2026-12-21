"""Scene-cut detection, so tracks and plate evidence never carry from one shot into the next.

A cut is a large jump between consecutive frames in colour distribution (HSV histogram, Bhattacharyya
distance) or in mean grey level difference. Same rule as the wildfire demo.
"""

from __future__ import annotations

import cv2

CUT_DISTANCE = 0.35
CUT_PIXEL_DIFF = 35


class SceneCuts:
    def __init__(self) -> None:
        self.hist = None
        self.gray = None

    def __call__(self, frame) -> bool:
        """True if `frame` starts a new shot."""
        small = cv2.resize(frame, (160, 90))
        hist = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        gray = cv2.resize(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (64, 36))
        prev_hist, prev_gray, self.hist, self.gray = self.hist, self.gray, hist, gray
        if prev_hist is None:
            return False
        return (cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > CUT_DISTANCE
                or cv2.mean(cv2.absdiff(prev_gray, gray))[0] > CUT_PIXEL_DIFF)
