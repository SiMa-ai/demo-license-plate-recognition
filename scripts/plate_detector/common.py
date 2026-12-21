"""Shared constants, preprocessing and host-side decode for the YOLO11s licence-plate detector.

Preprocessing contract (same as Ultralytics YOLO11 inference and the registry yolo11s scripts):
RGB, letterbox to 640x640 (scale = min(640/h, 640/w), cv2 INTER_LINEAR resize, centred pad with value 114,
odd padding pixel on the right/bottom), then float32 / 255. No mean/std.
"""

from __future__ import annotations

import numpy as np

IMAGE_SIZE = 640
FILL = 114
CLASS_COUNT = 1
REG_MAX = 16
STRIDES = (8, 16, 32)
GRIDS = [IMAGE_SIZE // s for s in STRIDES]
ANCHOR_COUNT = sum(g * g for g in GRIDS)
INPUT = "images"
INPUT_SHAPE = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
# Raw Detect heads of model.23: DFL box logits (cv2) then class logits (cv3), P3..P5.
HEADS = {
    f"{name}_{level}": f"/model.23/{branch}.{level}/{branch}.{level}.2/Conv_output_0"
    for name, branch in (("bbox", "cv2"), ("class_logit", "cv3"))
    for level in range(len(STRIDES))
}
OUTPUT_SHAPES = {
    f"{name}_{level}": [1, channels, IMAGE_SIZE // stride, IMAGE_SIZE // stride]
    for name, channels in (("bbox", 4 * REG_MAX), ("class_logit", CLASS_COUNT))
    for level, stride in enumerate(STRIDES)
}
OUTPUTS = list(OUTPUT_SHAPES)

ANCHORS = np.concatenate(
    [np.stack(np.meshgrid(np.arange(g) + 0.5, np.arange(g) + 0.5), axis=-1).reshape(-1, 2) for g in GRIDS]
)
ANCHOR_STRIDES = np.repeat(STRIDES, [g * g for g in GRIDS]).astype(np.float64)[:, None]


def letterbox_geometry(width: int, height: int):
    gain = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    resized = (round(width * gain), round(height * gain))
    pad_x, pad_y = (IMAGE_SIZE - resized[0]) / 2, (IMAGE_SIZE - resized[1]) / 2
    return gain, resized, (round(pad_x - 0.1), round(pad_y - 0.1), round(pad_x + 0.1), round(pad_y + 0.1))


def letterbox(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 HWC -> letterboxed RGB uint8 640x640x3."""
    import cv2

    height, width = rgb.shape[:2]
    _, resized, (left, top, right, bottom) = letterbox_geometry(width, height)
    if resized != (width, height):
        rgb = cv2.resize(rgb, resized, interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(FILL, FILL, FILL))


def to_float(letterboxed: np.ndarray) -> np.ndarray:
    """Letterboxed uint8 HWC (or NHWC) -> float32 in [0, 1]."""
    return letterboxed.astype(np.float32) / np.float32(255)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))


def to_nchw_levels(outputs, layout: str):
    """Return the six head tensors as NCHW float64 arrays (input may be NHWC from the SDK)."""
    result = []
    for name, out in zip(OUTPUTS, outputs):
        out = np.asarray(out, dtype=np.float64)
        if layout == "NHWC":
            out = out.transpose(0, 3, 1, 2)
        if list(out.shape) != OUTPUT_SHAPES[name]:
            raise ValueError(f"{name}: shape {out.shape}, expected {OUTPUT_SHAPES[name]}")
        result.append(out)
    return result


def decode_all(outputs, layout: str = "NCHW") -> np.ndarray:
    """Ultralytics Detect decode of all 8400 anchors -> (8400, 5) [cx, cy, w, h, score] in input pixels.

    DFL: softmax over 16 bins per side, expectation; dist2bbox (ltrb around the anchor centre) * stride;
    class score = sigmoid(logit).
    """
    levels = to_nchw_levels(outputs, layout)
    box = np.concatenate([o.reshape(4 * REG_MAX, -1) for o in levels[:3]], axis=1).T  # (A, 64)
    cls = np.concatenate([o.reshape(CLASS_COUNT, -1) for o in levels[3:]], axis=1).T  # (A, 1)
    logits = box.reshape(-1, 4, REG_MAX)
    w = np.exp(logits - logits.max(axis=2, keepdims=True))
    dist = (w @ np.arange(REG_MAX)) / w.sum(axis=2)  # (A, 4) l, t, r, b
    lt, rb = dist[:, :2], dist[:, 2:]
    x1y1, x2y2 = ANCHORS - lt, ANCHORS + rb
    cxcy, wh = (x1y1 + x2y2) / 2, x2y2 - x1y1
    return np.column_stack([cxcy * ANCHOR_STRIDES, wh * ANCHOR_STRIDES, sigmoid(cls[:, 0])])


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between xyxy boxes a (n,4) and b (m,4)."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def detect(outputs, layout: str = "NCHW", conf: float = 0.25, iou: float = 0.7, max_det: int = 300) -> np.ndarray:
    """Decode + greedy NMS -> (k, 5) [x1, y1, x2, y2, score] in letterboxed input pixels, best first."""
    rows = decode_all(outputs, layout)
    rows = rows[rows[:, 4] > conf]
    boxes = np.column_stack([rows[:, :2] - rows[:, 2:4] / 2, rows[:, :2] + rows[:, 2:4] / 2])
    order = np.argsort(-rows[:, 4], kind="stable")
    boxes, scores = boxes[order], rows[order, 4]
    keep = []
    suppressed = np.zeros(len(boxes), dtype=bool)
    for i in range(len(boxes)):
        if suppressed[i]:
            continue
        keep.append(i)
        if len(keep) >= max_det:
            break
        suppressed |= iou_matrix(boxes[i : i + 1], boxes)[0] > iou
    return np.column_stack([boxes[keep], scores[keep]]) if keep else np.zeros((0, 5))
