# Models

| File | What it is | Source model | Precision | Used as |
| --- | --- | --- | --- | --- |
| `yolo26m_w8a8_mpk.tar.gz` | Compiled Modalix MPK, COCO 80-class detector | Ultralytics YOLO26m (COCO), from the SiMa model browser, id `yolo26m` | `w8a8` (INT8) | `models.vehicle`: finds cars, motorcycles, buses and trucks |
| `license_plate_yolo11s_w16a16_mpk.tar.gz` | Compiled Modalix MPK, 1-class plate detector | [morsetechlab/yolov11-license-plate-detection](https://huggingface.co/morsetechlab/yolov11-license-plate-detection) `license-plate-finetune-v1s` (YOLO11s), revision `251a30d7daedca065f56e04b0af04052c907c68f` | `w16a16` (BF16) | `models.plate`: finds number plates |
| `plate_ocr_ppocrv4_bf16_mpk.tar.gz` | Compiled Modalix MPK, text-line recognizer (CTC) | PaddleOCR PP-OCRv4 English mobile recognizer (`en_PP-OCRv4_mobile_rec`) | `w16a16` (BF16) | `models.ocr`: reads each plate |
| `en_dict.txt` | The recognizer's 96 characters; CTC class `i > 0` is line `i - 1` | PaddleOCR | - | `models.ocr.dictionary` |
| `coco_labels.txt` | 80 COCO class names, in model output order | - | - | `models.vehicle.labels` |
| `licenses/ULTRALYTICS_AGPL-3.0.txt` | GNU AGPL-3.0 | - | - | both detectors |
| `licenses/PADDLEOCR_APACHE-2.0.txt` | Apache-2.0 | - | - | the recognizer |

SHA-256:

```text
aee9f2c37f30f56256bb6b436855c6347a3c9a76b1caaf5779dfc999bcb7c1c4  yolo26m_w8a8_mpk.tar.gz
fe130dea0dd5f016b4449751a7b980f6198d388dea9d666319880ad79469ca23  license_plate_yolo11s_w16a16_mpk.tar.gz
0c1ef7b42337e2df6ad0168209ce1d9292ab625d78ae227059e542c4d2e1e729  plate_ocr_ppocrv4_bf16_mpk.tar.gz
```

The `*.tar.gz` files are committed directly; no Git LFS is needed.

## Inputs and outputs

- **Detectors:** 640x640 letterboxed RGB (pad 114, /255). Neat does the letterbox, the BGR-to-RGB
  conversion and the box decode on the device: `BoxDecodeType.YoloV26` for YOLO26m, `BoxDecodeType.YoloV8`
  for the YOLO11s plate detector, whose graph is cut at its raw box (DFL) and class-logit heads.
- **Recognizer:** one text line, RGB, resized to height 48 keeping its aspect ratio, right-padded with
  grey (128) to width 320, /255. The host does the resize (`src/lpr/utils/plates.py`, `rec_input`);
  PaddleOCR's normalization is folded into the model's first layer. Output: 40 time steps x 97 CTC
  logits, decoded greedily on the host.

## Why these precisions

INT8 is used only where it stays within 5% of the BF16 (w16a16) model.

- **Plate detector:** agreement with the floating-point model on 30 held-out frames with 37 plates
  (SDK host execution of the quantized nets):

  | Precision | Plates found (recall vs float) | Precision vs float | Mean box IoU |
  | --- | --- | --- | --- |
  | w16a16 (used) | 37 / 37 (1.000) | 1.000 | 0.990 |
  | w8a16 | 36 / 37 (0.973) | 1.000 | 0.972 |
  | w8a8 | 30 / 37 (0.811) | 0.968 | 0.953 |

  INT8 (w8a8) loses small and distant plates, so the demo uses BF16. On the DevKit the BF16 plate
  detector takes 11.8 ms per frame.
- **Recognizer:** exact-match plate reads on 98 held-out London plate crops (SDK host execution, after the
  UK-format correction): float 46.9%, BF16 46.9%, INT8 22.4%. INT8 compilation zeroes whole weight
  channels in 11 convolutions and halves the reads, so the demo uses BF16.
- **Vehicle detector:** the model browser's INT8 YOLO26m; vehicles are large, easy objects.

A single plate read is often imperfect: look-alike characters (`1`/`I`, `0`/`O`) and a dropped
character are the usual errors. The app corrects look-alikes by plate format and votes many reads per
tracked vehicle (see the main README), and shows 12 of 12 plates correctly on the sample clip.

## Rebuilding

- **`yolo26m`:** download it from the model browser with `sima-cli` 2.1.20 or newer:

  ```bash
  sima-cli models download --id yolo26m --variant w8a8
  ```

- **Plate detector:** the export, graph cut, calibration, compile and accuracy scripts are in
  [`../scripts/plate_detector/`](../scripts/plate_detector/). Run them in order with an Ultralytics
  environment for export and the SiMa Model Compiler 3.0 environment (with `mla-masm` on `PATH`) for the
  rest: `convert.py` (export to ONNX and cut the heads), `calibration.py`, `compile.py --precision w16a16`,
  `accuracy.py`. Each script's `--help` lists its arguments.
- **Recognizer:** see [`../scripts/plate_ocr/`](../scripts/plate_ocr/).
