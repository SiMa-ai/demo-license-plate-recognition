"""Build the INT8 calibration set and the plate-containing evaluation set.

Calibration: CAL_PER_CLIP frames evenly spaced over each lpr-media clip (offset 0) plus the vehicle-plate-pipeline
stills, letterboxed exactly as at runtime. Evaluation: EVAL_SCAN frames per clip on a shifted grid (offset 0.5,
so disjoint from calibration frames); the float ONNX picks the ones with >=1 plate at conf 0.25, up to EVAL_COUNT,
round-robin across clips. Both are stored as letterboxed RGB uint8 NHWC (divide by 255 to get the model input).

Run with the venv that has cv2 + onnxruntime (venv-convert).
"""

import argparse
from pathlib import Path

import numpy as np

from common import INPUT, detect, letterbox, to_float
from frames import MEDIA, STILLS, still, video_frames

CAL_PER_CLIP = 50
EVAL_SCAN = 150
EVAL_COUNT = 30


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads-onnx", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    import onnxruntime as ort

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cal, cal_names = [], []
    for path in MEDIA:
        for index, rgb in video_frames(path, CAL_PER_CLIP, offset=0.0):
            cal.append(letterbox(rgb))
            cal_names.append(f"{Path(path).name}#{index}")
    for path in STILLS:
        cal.append(letterbox(still(path)))
        cal_names.append(Path(path).name)
    np.savez_compressed(args.output_dir / "calibration.npz", images=np.stack(cal), names=np.array(cal_names))
    print(f"calibration: {len(cal)} frames")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(str(args.heads_onnx), so, providers=["CPUExecutionProvider"])
    per_clip = []
    for path in MEDIA:
        found = []
        for index, rgb in video_frames(path, EVAL_SCAN, offset=0.5):
            lb = letterbox(rgb)
            dets = detect(sess.run(None, {INPUT: to_float(lb).transpose(2, 0, 1)[None].copy()}))
            if len(dets):
                found.append((f"{Path(path).name}#{index}", lb, len(dets)))
        print(f"{Path(path).name}: {len(found)}/{EVAL_SCAN} scanned frames contain plates")
        per_clip.append(found)
    chosen = []
    while len(chosen) < EVAL_COUNT and any(per_clip):
        for found in per_clip:
            if found and len(chosen) < EVAL_COUNT:
                # take evenly from each clip's list
                chosen.append(found.pop(len(found) // 2 if len(chosen) % 2 else 0))
    chosen.sort(key=lambda item: item[0])
    np.savez_compressed(args.output_dir / "eval.npz", images=np.stack([c[1] for c in chosen]),
                        names=np.array([c[0] for c in chosen]))
    print(f"evaluation: {len(chosen)} frames, {sum(c[2] for c in chosen)} float plates at conf 0.25")
    for c in chosen:
        print("  ", c[0], c[2])


if __name__ == "__main__":
    main()
