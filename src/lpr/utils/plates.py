"""Plate geometry and text helpers: plate-to-vehicle assignment, recognizer input, CTC decode.

Pure NumPy/OpenCV, no Neat, so it is unit-tested on a host.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from .voting import CharRead

REC_H, REC_W = 48, 320        # Recognizer input (PP-OCRv4 English rec, see models/README.md).
REC_PAD = 128                 # Mid-grey right padding: 0.0 in Paddle's [-1, 1] input space.
TWO_LINE_ASPECT = 3.6         # Plates narrower than this (width / height) may be two-line: read both ways.

# UK current-format plates (since 2001) are two letters, two digits, three letters: "LL00LLL". Where the
# recognizer confuses look-alikes, the position tells which one it must be.
UK_PATTERN = "LLDDLLL"
UK_OLDER_PATTERNS = ("LDDDLLL", "LLLDDDL")   # prefix (1983-2001) and suffix (1963-1983) plates, as read
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}
TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "U": "0", "I": "1", "L": "1", "J": "1", "Z": "2", "A": "4",
            "S": "5", "G": "6", "T": "7", "B": "8"}
PLATE_FORMATS = ("uk", "any")

BBox = tuple[float, float, float, float]


def load_charset(path: Path | str) -> list[str]:
    """CTC classes: index 0 is the blank, then one character per dictionary line (the file's last
    lines are spaces, so the space class is already included: 96 lines + blank = 97 classes)."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    if not lines:
        raise ValueError(f"recognizer dictionary is empty: {path}")
    return ["<blank>", *lines]


def ctc_decode(logits: np.ndarray, charset: list[str]) -> list[CharRead]:
    """Greedy CTC: argmax per step, merge repeats, drop blanks. Returns each kept character with its
    softmax probability, so callers can weigh characters, not only whole strings."""
    logits = np.asarray(logits, dtype=np.float32).reshape(-1, len(charset))
    idx = logits.argmax(axis=1)
    keep = np.ones(len(idx), dtype=bool)
    keep[1:] = idx[1:] != idx[:-1]
    keep &= idx != 0
    if not keep.any():
        return []
    rows, kept = logits[keep], idx[keep]
    probs = 1.0 / np.exp(rows - rows[np.arange(len(kept)), kept][:, None]).sum(axis=1)
    return [CharRead(charset[i], float(p)) for i, p in zip(kept, probs)]


def plate_chars(reads: list[CharRead]) -> list[CharRead]:
    """Keep plate characters only (A-Z, 0-9), uppercased. Spaces, dashes, dots and the EU/GB band
    letters' decorations are dropped, so 'LM17 VWR' and 'LM17-VWR' are the same plate."""
    out = []
    for read in reads:
        c = read.char.upper()
        if len(c) == 1 and ("A" <= c <= "Z" or "0" <= c <= "9"):
            out.append(CharRead(c, read.prob))
    return out


def _shape(chars: list[CharRead]) -> str:
    return "".join("D" if c.char.isdigit() else "L" for c in chars)


def fit_uk(chars: list[CharRead]) -> list[CharRead] | None:
    """The read as a UK current-format plate, swapping look-alikes by position (1->I in a letter slot,
    O->0 in a digit slot, ...). None if it cannot be one: wrong length, a character that fits neither, or
    a read that is already a valid older-format plate (A123BCD stays A123BCD)."""
    if len(chars) != len(UK_PATTERN) or _shape(chars) in UK_OLDER_PATTERNS:
        return None
    out = []
    for read, kind in zip(chars, UK_PATTERN):
        c = read.char
        if kind == "L":
            c = TO_LETTER.get(c, c)
            if not c.isalpha():
                return None
        else:
            c = TO_DIGIT.get(c, c)
            if not c.isdigit():
                return None
        out.append(CharRead(c, read.prob))
    return out


def normalize(chars: list[CharRead], plate_format: str) -> list[CharRead]:
    """With `uk`, a read that can be a UK current-format plate is corrected to one; any other read
    (older, foreign or personalised plates) is kept exactly as read."""
    if plate_format == "uk":
        fitted = fit_uk(chars)
        if fitted is not None:
            return fitted
    return chars


def fits_format(chars: list[CharRead], plate_format: str) -> bool:
    """True if a (normalized) read is a whole plate of the expected format: any UK format for `uk`, any
    read at all for `any`."""
    if plate_format != "uk":
        return True
    return _shape(chars) == UK_PATTERN or _shape(chars) in UK_OLDER_PATTERNS


def read_rank(chars: list[CharRead], plate_format: str) -> tuple:
    """How good one candidate reading of a plate is: a read that fits the plate format beats one that does
    not, then higher mean character confidence wins."""
    fits = plate_format == "uk" and fit_uk(chars) is not None
    mean = sum(c.prob for c in chars) / len(chars) if chars else 0.0
    return (fits, mean)


def is_two_line(width: float, height: float) -> bool:
    return height > 0 and width / height < TWO_LINE_ASPECT


def crop_plate(frame: np.ndarray, box: BBox, pad: float = 0.06) -> np.ndarray | None:
    """Crop a plate box with a small margin, clipped to the frame. None if the crop is empty."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    ix1, iy1 = max(0, int(math.floor(x1 - px))), max(0, int(math.floor(y1 - py)))
    ix2, iy2 = min(w, int(math.ceil(x2 + px))), min(h, int(math.ceil(y2 + py)))
    if ix2 - ix1 < 2 or iy2 - iy1 < 2:
        return None
    return frame[iy1:iy2, ix1:ix2]


def plate_readings(crop: np.ndarray) -> list[list[np.ndarray]]:
    """Ways to read a plate crop, each a list of text lines read top first.

    A wide plate is one line. A squarer one may be one line or two (UK vans and motorcycles use two-line
    plates, and the aspect ratios overlap), so it is read both ways and the caller keeps the better one.
    """
    h, w = crop.shape[:2]
    if not is_two_line(w, h):
        return [[crop]]
    mid = h // 2
    overlap = max(1, h // 20)
    return [[crop], [crop[: mid + overlap], crop[mid - overlap:]]]


def rec_input(line_bgr: np.ndarray) -> np.ndarray:
    """Recognizer input: RGB, aspect-preserving resize to height 48, right-padded to width 320."""
    rgb = cv2.cvtColor(line_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    new_w = min(REC_W, max(1, int(math.ceil(REC_H * w / float(h)))))
    resized = cv2.resize(rgb, (new_w, REC_H), interpolation=cv2.INTER_LINEAR)
    out = np.full((REC_H, REC_W, 3), REC_PAD, dtype=np.uint8)
    out[:, :new_w] = resized
    return out


def _area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _intersection(a: BBox, b: BBox) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def assign_plates(vehicles: dict[int, BBox], plates: list[tuple[BBox, float]],
                  min_inside: float = 0.8) -> dict[int, tuple[BBox, float]]:
    """Give each vehicle at most one plate and each plate at most one vehicle.

    A plate can belong to a vehicle only if at least `min_inside` of the plate lies inside the vehicle
    box and the plate's centre is in the vehicle's lower 3/4 (plates are not on roofs). When boxes
    overlap (a car behind another), the plate goes to the smallest vehicle box that contains it: the
    nearer, unoccluded vehicle. Pairs are taken greedily by (vehicle area, -plate score), so the result
    does not depend on detection order.
    """
    pairs = []
    for vid, vbox in vehicles.items():
        vh = vbox[3] - vbox[1]
        for pi, (pbox, score) in enumerate(plates):
            parea = _area(pbox)
            if parea <= 0 or _intersection(vbox, pbox) / parea < min_inside:
                continue
            cy = 0.5 * (pbox[1] + pbox[3])
            if cy < vbox[1] + 0.25 * vh:
                continue
            pairs.append((_area(vbox), -score, vid, pi))
    pairs.sort()
    taken_v, taken_p, out = set(), set(), {}
    for _a, _s, vid, pi in pairs:
        if vid in taken_v or pi in taken_p:
            continue
        taken_v.add(vid)
        taken_p.add(pi)
        out[vid] = plates[pi]
    return out


def format_plate(text: str) -> str:
    """Display spacing for the common UK format (LL00LLL -> 'LL00 LLL'); other plates are shown as read."""
    if (len(text) == 7 and text[:2].isalpha() and text[2:4].isdigit() and text[4:].isalpha()):
        return f"{text[:4]} {text[4:]}"
    return text
