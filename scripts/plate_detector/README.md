# Plate detector: export, compile and check

Rebuilds `models/license_plate_yolo11s_w16a16_mpk.tar.gz` from the upstream checkpoint
[morsetechlab/yolov11-license-plate-detection](https://huggingface.co/morsetechlab/yolov11-license-plate-detection)
`license-plate-finetune-v1s.pt` (revision `251a30d7daedca065f56e04b0af04052c907c68f`, sha256
`95e50c25ab7066dd0ca5aec18fa80349676db08697780d1149576461174d2381`, GNU AGPL-3.0).

## Environments

- **Export** (`convert.py`, `calibration.py`): Python with `ultralytics` 8.4, `torch`, `onnx`, `onnxsim`,
  `onnxruntime` and OpenCV.
- **Compile and check** (`compile.py`, `accuracy.py`): the SiMa Model Compiler 3.0 environment, with the
  `mla-masm` assembler on `PATH` (it ships in the SDK's `model-compiler/bin`).

## Media

Calibration and evaluation frames come from video clips in `$LPR_MEDIA_DIR` (default `./media`) and still
images in `$LPR_MEDIA_DIR/stills/`. The published MPK used these Wikimedia Commons clips (public domain or
CC0), downloaded as WebM/Ogg:

- `BLK-HDPTZ12_Security_Camera_Parking_Lot_Surveillance_Video.webm`
- `Telepass_A20_Buonfornello.webm`
- `dashcam_urban.ogv`

The demo's sample clip was not used for calibration or evaluation.

## Steps

```bash
# 1. Export to ONNX (opset 12, 640x640, no NMS), cut at the raw box and class heads, and check that the
#    host decode of the cut heads matches Ultralytics on real frames.
python convert.py --checkpoint license-plate-finetune-v1s.pt --output-dir onnx
# 2. Calibration (152 frames) and evaluation (30 frames with plates) sets, disjoint.
python calibration.py --heads-onnx onnx/license_plate_yolo11s_heads.onnx --output-dir work/data
# 3. Compile. BF16 is the one the demo uses; w8a8 needs the calibration set.
python compile.py --model onnx/license_plate_yolo11s_heads.onnx --precision w16a16 --output-dir .
# 4. Agreement of the quantized net with the float ONNX on the evaluation frames.
python accuracy.py --onnx onnx/license_plate_yolo11s_heads.onnx --eval work/data/eval.npz \
    --net w16a16=work/build/license_plate_yolo11s_w16a16/quantized/license_plate_yolo11s_w16a16.sima
```

Each compile takes 5 to 15 minutes. Host execution of a BF16 net is slow (minutes per frame); `accuracy.py`
can split the work with `--shard k/n` and combine it with `--merge n`. Results are in
[`../../models/README.md`](../../models/README.md#why-these-precisions).
