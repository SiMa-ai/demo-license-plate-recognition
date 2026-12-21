# Third-party notices

This repository includes or depends on the following third-party material. This file does not grant a
license for this repository's own code. For that, ask the repository owner.

## Models

| Item | Upstream | License |
| --- | --- | --- |
| `models/yolo26m_w8a8_mpk.tar.gz` | Ultralytics YOLO26m (COCO-pretrained), compiled for SiMa Modalix | GNU AGPL-3.0, as shipped with the model package: [`models/licenses/ULTRALYTICS_AGPL-3.0.txt`](models/licenses/ULTRALYTICS_AGPL-3.0.txt) |
| `models/license_plate_yolo11s_*_mpk.tar.gz` | [morsetechlab/yolov11-license-plate-detection](https://huggingface.co/morsetechlab/yolov11-license-plate-detection) (Ultralytics YOLO11s, revision `251a30d7daedca065f56e04b0af04052c907c68f`), compiled for SiMa Modalix | GNU AGPL-3.0 (same license text as above) |
| `models/plate_ocr_ppocrv4_bf16_mpk.tar.gz`, `models/en_dict.txt` | PaddleOCR PP-OCRv4 English text recognizer and its character dictionary, compiled for SiMa Modalix | Apache-2.0: [`models/licenses/PADDLEOCR_APACHE-2.0.txt`](models/licenses/PADDLEOCR_APACHE-2.0.txt) |

Ultralytics: https://github.com/ultralytics/ultralytics. PaddleOCR: https://github.com/PaddlePaddle/PaddleOCR.

## Datasets (used to train or evaluate, not included)

| Dataset | Upstream | License |
| --- | --- | --- |
| COCO (via the YOLO26m pretrained weights) | https://cocodataset.org | See the COCO terms of use |
| License Plate Recognition (the plate detector's training data) | Roboflow Universe, `roboflow-universe-projects/license-plate-recognition-rxg4e` | CC BY 4.0, as listed on Roboflow Universe |

## Sample video

| File | Upstream | License |
| --- | --- | --- |
| `assets/samples/demo_license_plate_recognition_input.mp4` | Two London street clips from Pexels | Pexels license. Sources, edits and checksums: [`assets/samples/demo_license_plate_recognition_input_SOURCE.md`](assets/samples/demo_license_plate_recognition_input_SOURCE.md) |
| `docs/videos/demo_license_plate_recognition_output.mp4`, `docs/images/demo.webp` | The demo's output on that clip | Pexels license, as above. |

## Code

| Path | Upstream | License |
| --- | --- | --- |
| `src/lpr/utils/tracker.py`, `src/lpr/utils/frame_reader.py` | sima-neat/apps examples | Apache-2.0 |
| `tests/utils/config_cases.py`, `tests/utils/metadata_json_listener.py` | sima-neat/apps test utilities | Apache-2.0 |

## Runtime dependencies (not included)

- Neat Library and `pyneat`: provided with the SiMa SDK and the DevKit image.
- OpenCV, NumPy and PyYAML: installed separately, each under its own license.
