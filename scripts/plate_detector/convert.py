"""Export the YOLO11s licence-plate checkpoint to ONNX (static 1x3x640x640, opset 12, no NMS), fold constants
with onnxsim, check raw heads vs PyTorch on synthetic inputs, cut at the raw heads (surgery.py) and verify that
the host decode of the cut heads reproduces Ultralytics' decoded output on real frames.

Run with the Ultralytics 8.4.0 venv:
  python convert.py --checkpoint <pt> --output-dir <dir>
"""

import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx

from common import HEADS, INPUT, INPUT_SHAPE, OUTPUTS, decode_all, detect, iou_matrix, letterbox, to_float
from frames import MEDIA, STILLS, still, video_frames
from surgery import SOURCE_OUTPUT_SHAPES, prepare_model

EXPORTER = "8.4.0"
SEEDS = range(123, 133)


def validate_export(path):
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    if [i.version for i in model.opset_import if not i.domain] != [12]:
        raise ValueError("export requires opset 12")
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*model.graph.input, *model.graph.output]}
    if shapes != {INPUT: INPUT_SHAPE, **SOURCE_OUTPUT_SHAPES}:
        raise ValueError(f"unexpected interface {shapes}")


def fold_constants(path):
    from onnxsim import simplify

    model, valid = simplify(onnx.load(path), perform_optimization=False,
                            overwrite_input_shapes={INPUT: INPUT_SHAPE}, dynamic_input_shape=False)
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded export")
    onnx.save(model, path)


def real_frames():
    for path in MEDIA:
        for index, frame in video_frames(path, 3, offset=0.37):
            yield f"{Path(path).stem}#{index}", frame
    for path in STILLS:
        yield Path(path).stem, still(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    full = out / "license_plate_yolo11s.onnx"
    heads_path = out / "license_plate_yolo11s_heads.onnx"
    print("checkpoint sha256", hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())

    with tempfile.TemporaryDirectory(prefix="lp-yolo11s-") as tmp:
        os.environ.update({"YOLO_AUTOINSTALL": "False", "YOLO_OFFLINE": "True", "YOLO_CONFIG_DIR": tmp})
        import onnxruntime as ort
        import torch
        import ultralytics
        from ultralytics import YOLO

        if ultralytics.__version__ != EXPORTER:
            raise RuntimeError(f"expected Ultralytics {EXPORTER}, found {ultralytics.__version__}")
        torch.set_num_threads(8)
        ckpt = Path(tmp) / "license-plate-finetune-v1s.pt"
        shutil.copyfile(args.checkpoint, ckpt)
        detector = YOLO(str(ckpt))
        print("names", detector.names)
        exported = detector.export(format="onnx", imgsz=640, batch=1, device="cpu", opset=12, half=False,
                                   dynamic=False, simplify=False, nms=False)
        shutil.move(exported, full)
        fold_constants(full)
        validate_export(full)
        reference = detector.model.cpu().eval()
        reference.model[-1].export = False  # Detect returns (decoded, {"boxes","scores",...} raw)

        # 1) synthetic: raw head tensors from the full ONNX vs PyTorch
        model = onnx.load(full)
        model.graph.output.extend(onnx.helper.make_empty_tensor_value_info(HEADS[n]) for n in OUTPUTS)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 8
        full_sess = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
        for seed in SEEDS:
            x = np.random.RandomState(seed).uniform(0, 1, INPUT_SHAPE).astype(np.float32)
            with torch.inference_mode():
                raw = reference(torch.from_numpy(x))[1]
            got = full_sess.run([HEADS[n] for n in OUTPUTS], {INPUT: x})
            for key, levels in (("boxes", got[:3]), ("scores", got[3:])):
                joined = np.concatenate([v.reshape(1, v.shape[1], -1) for v in levels], axis=2)
                np.testing.assert_allclose(joined, raw[key].numpy(), rtol=1e-3, atol=1e-3, err_msg=key)
        print(f"synthetic PyTorch/ONNX raw-head check passed, seeds {SEEDS.start}-{SEEDS.stop - 1}")

        # 2) surgery
        prepare_model(full, heads_path)
        heads_sess = ort.InferenceSession(str(heads_path), so, providers=["CPUExecutionProvider"])
        if [o.name for o in heads_sess.get_outputs()] != OUTPUTS:
            raise RuntimeError("unexpected output order")

        # 3) real frames: host decode of cut heads vs Ultralytics decoded output (PyTorch + full ONNX output0)
        worst_box = worst_score = 0.0
        for label, rgb in real_frames():
            x = to_float(letterbox(rgb)).transpose(2, 0, 1)[None].copy()
            heads = heads_sess.run(None, {INPUT: x})
            mine = decode_all(heads)  # (8400, 5)
            with torch.inference_mode():
                torch_dec = reference(torch.from_numpy(x))[0][0].numpy().T  # (8400, 5) xywh + score
            onnx_dec = full_sess.run(["output0"], {INPUT: x})[0][0].T
            box_diff = max(np.abs(mine[:, :4] - torch_dec[:, :4]).max(), np.abs(mine[:, :4] - onnx_dec[:, :4]).max())
            score_diff = max(np.abs(mine[:, 4] - torch_dec[:, 4]).max(), np.abs(mine[:, 4] - onnx_dec[:, 4]).max())
            worst_box, worst_score = max(worst_box, box_diff), max(worst_score, score_diff)
            dets = detect(heads)
            ul = detector.predict(rgb[..., ::-1].copy(), imgsz=640, conf=0.25, iou=0.7, verbose=False)[0]
            print(f"  {label:60s} box max|d|={box_diff:.2e}px score max|d|={score_diff:.2e} "
                  f"plates(host)={len(dets)} plates(ultralytics.predict)={len(ul.boxes)} "
                  f"top={dets[0, 4] if len(dets) else 0:.3f}")
        print(f"REAL-FRAME DECODE CHECK: worst box diff {worst_box:.3e} px, worst score diff {worst_score:.3e}")
        if worst_box > 1e-2 or worst_score > 1e-4:
            raise RuntimeError("surgered heads do not reproduce Ultralytics output")
    print("wrote", full, "and", heads_path)


if __name__ == "__main__":
    main()
