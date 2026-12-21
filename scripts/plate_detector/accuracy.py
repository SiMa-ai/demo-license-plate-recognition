#!/usr/bin/env python3
"""Host accuracy check: SDK quantized-net execution (Model.execute on the saved .sima net) vs the float ONNX on
the plate-containing evaluation frames. Both are decoded identically (common.detect: DFL, dist2bbox, sigmoid,
NMS IoU 0.7). Reports, per precision: plate recall/precision vs float at IoU>0.5, mean matched IoU, score diffs.

  python accuracy.py --onnx ../onnx/license_plate_yolo11s_heads.onnx \
      --eval ../../work/data/eval.npz --net w16a16=<dir>/license_plate_yolo11s_w16a16.sima ...
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from afe.apis.defines import InputName
from afe.apis.model import Model

from common import INPUT, OUTPUT_SHAPES, OUTPUTS, decode_all, detect, iou_matrix, to_float


def match(ref: np.ndarray, got: np.ndarray, thr: float = 0.5):
    """Greedy one-to-one matching of reference detections (score order) to got detections by IoU."""
    pairs = []
    if len(ref) and len(got):
        iou = iou_matrix(ref[:, :4], got[:, :4])
        used = set()
        for i in range(len(ref)):
            for j in np.argsort(-iou[i]):
                if iou[i, j] <= thr:
                    break
                if j not in used:
                    used.add(j)
                    pairs.append((i, j, iou[i, j]))
                    break
    return pairs


def as_nchw(outputs):
    result = []
    for name, out in zip(OUTPUTS, outputs):
        out = np.asarray(out)
        expected = OUTPUT_SHAPES[name]
        if list(out.shape) != expected:
            out = out.transpose(0, 3, 1, 2)
        if list(out.shape) != expected:
            raise ValueError(f"{name}: {out.shape}")
        result.append(out)
    return result


def summarize(refs, gots, conf):
    n_ref = n_got = n_match = 0
    ious, sdiffs, frames_equal = [], [], 0
    for ref, got in zip(refs, gots):
        ref, got = ref[ref[:, 4] > conf], got[got[:, 4] > conf]
        pairs = match(ref, got)
        n_ref, n_got, n_match = n_ref + len(ref), n_got + len(got), n_match + len(pairs)
        frames_equal += len(pairs) == len(ref) == len(got)
        ious += [p[2] for p in pairs]
        sdiffs += [abs(ref[i, 4] - got[j, 4]) for i, j, _ in pairs]
    return {
        "conf": conf, "float_plates": n_ref, "quant_plates": n_got, "matched_iou>0.5": n_match,
        "recall_vs_float": n_match / max(n_ref, 1), "precision_vs_float": n_match / max(n_got, 1),
        "frames_identical_set": f"{frames_equal}/{len(refs)}",
        "mean_iou": float(np.mean(ious)) if ious else 0.0, "min_iou": float(np.min(ious)) if ious else 0.0,
        "mean_abs_score_diff": float(np.mean(sdiffs)) if sdiffs else 0.0,
        "max_abs_score_diff": float(np.max(sdiffs)) if sdiffs else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--net", action="append", required=True, help="label=<path to .sima>")
    parser.add_argument("--output", type=Path, required=True, help="json results")
    parser.add_argument("--shard", default="0/1", help="k/n: only run frames k, k+n, ... and save raw detections "
                        "to <output>.shard<k>.npz (merge with --merge)")
    parser.add_argument("--merge", type=int, help="combine n shard files of a previous sharded run and summarize")
    args = parser.parse_args()
    import onnxruntime as ort

    data = np.load(args.eval)
    images, names = to_float(data["images"]), list(data["names"])
    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    float_heads = [sess.run(None, {INPUT: img.transpose(2, 0, 1)[None].copy()}) for img in images]
    ref = [detect(h, conf=0.05) for h in float_heads]
    shard, shards = map(int, args.shard.split("/"))
    results = {}
    for spec in args.net:
        if args.merge:
            label = spec.split("=", 1)[0]
            got, logit_err, box_err = [None] * len(images), [], []
            for k in range(args.merge):
                part = np.load(f"{args.output}.{label}.shard{k}.npz", allow_pickle=True)
                for idx, det in zip(part["idx"], part["dets"]):
                    got[idx] = det
                logit_err += list(part["logit_err"]); box_err += list(part["box_err"])
            results[label] = {
                "conf_0.25": summarize(ref, got, 0.25),
                "conf_0.10": summarize(ref, got, 0.10),
                "max_class_logit_abs_err": float(max(logit_err)),
                "max_box_px_err_on_float_plate_anchors": float(max(box_err)),
            }
            print(json.dumps({label: results[label]}, indent=1), flush=True)
            continue
        label, path = spec.split("=", 1)
        path = Path(path)
        model = Model.load(path.name, str(path.parent))
        got, logit_err, box_err = [], [], []
        mine = list(range(shard, len(images), shards))
        for k in mine:
            img = images[k]
            outs = as_nchw(model.execute(inputs={InputName(INPUT): img[None]}, log_level=logging.WARNING))
            got.append(detect(outs, conf=0.05))
            fh = float_heads[k]
            logit_err.append(max(np.abs(o - f).max() for o, f in zip(outs[3:], fh[3:])))
            # decoded-score error on anchors the float model considers plates
            fd, qd = decode_all(fh), decode_all(outs)
            hot = fd[:, 4] > 0.25
            box_err.append(np.abs(fd[hot, :4] - qd[hot, :4]).max() if hot.any() else 0.0)
            print(f"[{label}] {names[k]}: float {len(ref[k][ref[k][:, 4] > .25])} / quant "
                  f"{len(got[-1][got[-1][:, 4] > .25])} plates; max class-logit err {logit_err[-1]:.3f}", flush=True)
        if shards > 1:
            dets = np.empty(len(got), dtype=object)
            dets[:] = got
            np.savez(f"{args.output}.{label}.shard{shard}.npz", idx=np.array(mine), dets=dets,
                     logit_err=np.array(logit_err), box_err=np.array(box_err))
            continue
        results[label] = {
            "conf_0.25": summarize(ref, got, 0.25),
            "conf_0.10": summarize(ref, got, 0.10),
            "max_class_logit_abs_err": float(max(logit_err)),
            "max_box_px_err_on_float_plate_anchors": float(max(box_err)),
        }
        print(json.dumps({label: results[label]}, indent=1), flush=True)
    if shards > 1 and not args.merge:
        return
    args.output.write_text(json.dumps({"frames": names, "results": results}, indent=1))


if __name__ == "__main__":
    main()
