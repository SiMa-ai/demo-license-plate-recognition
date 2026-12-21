# Licence Plate Recognition

Real-time vehicle tracking and number-plate reading for traffic, parking and access control, powered by
**SiMa.ai Modalix**. Every vehicle keeps one id while it is in view, and its plate is shown only once the
reads agree, so the screen never shows a guess.

[![Output video: London traffic, each vehicle boxed with its id and plate, and the list of plates read on the right](docs/images/demo.webp)](docs/videos/demo_license_plate_recognition_output.mp4)

[Watch Full Output Video here](docs/videos/demo_license_plate_recognition_output.mp4)

Three models run on the Modalix MLA: a COCO YOLO26m finds vehicles, a YOLO11s finds number plates, and a
PP-OCRv4 recognizer reads each plate. Tracking, plate-to-vehicle assignment and the reading vote run on
the DevKit's CPU.

## You need

- A SiMa.ai Modalix DevKit with **platform 3.0** and **Neat Library 0.6** (`dpkg -l sima-neat`).
- The DevKit's `pyneat` Python environment (`~/pyneat`). NumPy and OpenCV come with the DevKit image.
- A machine running [Insight](https://developer.sima.ai/software/tools/insight/) that the DevKit can
  reach, to watch the output.
- Optional: an H.264 or H.265 RTSP stream from a traffic or gate camera.

The models (`models/`) and a 37-second sample clip of London traffic (`assets/samples/`) are included in
this repository.

## Install and run

### 1. Get the code — on Modalix

```sh
git clone https://github.com/SiMa-ai/demo-license-plate-recognition.git
cd demo-license-plate-recognition
source ~/pyneat/bin/activate
pip install -r requirements.txt
```

`requirements.txt` only adds PyYAML. Do not install `opencv-python` into this environment: it replaces
the DevKit's OpenCV build (see [Troubleshooting](#troubleshooting)).

### 2. Point it at Insight — on Modalix

Set the address of the machine running Insight, as the DevKit reaches it, in `configs/config.yaml`:

```yaml
output:
  insight:
    host: <insight-host-ip>
```

Check the configuration without loading models:

```sh
python3 src/lpr/main.py --config configs/config.yaml --validate-config-only
```

### 3. Start the demo — on Modalix

```sh
python3 src/lpr/main.py --config configs/config.yaml
```

Stop it with Ctrl-C. At the end it prints every plate it read.

### 4. Watch it — in Insight

Open channel `0` (`output.insight.channel`).

## Try it

| Scene in the sample clip | What you should see |
| --- | --- |
| Queue of cars, vans and buses near Parliament Square, 0–26 s | Plates near the camera are read one by one and listed on the right: `KF19 XXA` on the taxi (5.7 s), then `LN54 ZNA`, `EJ13 NLU`, `LJ17 XNP`, `LL59 ONH`, the two-line van plate `LM17 VWR` (16.6 s) and `AB13 ALB`. Cars far up the street stay grey: their plates are too small to read. |
| Scene cut to a roundabout in west London, 26 s | Every vehicle gets a new id; no plate carries over from the first scene |
| Roundabout traffic, 26–37 s | `DA59 VPP`, `GU54 FUP`, `WU16 YGC`, the German plate `PLÖ QW 653` (shown as `PLOQW653`) and `GK09 VTC` |

Boxes: **green** with the plate once it is read, **amber** `reading...` while a plate is being read, and
thin **grey** for vehicles with no readable plate yet.

For a live camera, set `source.type: rtsp`, `source.rtsp.url` and `source.rtsp.codec` in
`configs/config.yaml`. Plates read best when they are at least about 80 pixels wide in the frame.

## How it works

```text
                                    +--> YOLO26m COCO (MLA) ---> vehicles --> tracker (one id per vehicle)
video file / RTSP --> BGR frame ----+                                                  |
                                    +--> YOLO11s plates (MLA) --> plates --> assign each plate to one vehicle
                                                                                       |
                       per plate: crop --> 1 or 2 text lines --> PP-OCRv4 (MLA) --> characters + confidence
                                                                                       |
                                    vote per vehicle --> plate shown only when unambiguous --> Insight
```

- **Vehicles are tracked.** Cars, motorcycles, buses and trucks keep one id across frames, even when the
  detector flips between car and truck; the label shown is the majority vote. A scene cut clears every
  track, so no id or plate ever carries into a different shot.
- **Each plate belongs to one vehicle.** A plate is assigned to a vehicle only if it lies inside that
  vehicle's box, below its roofline. When boxes overlap, the plate goes to the smallest box that
  contains it (the nearer vehicle). No plate is given to two vehicles, and no vehicle gets two plates.
- **Two-line plates are read line by line.** A squarish plate (two-line plates are common on UK vans and
  motorcycles) is read both as one line and as top and bottom lines, and the better reading is kept.
- **The plate format fixes look-alikes.** With `plates.format: uk`, a read that can be a UK `AB12 CDE`
  plate has look-alikes fixed by position: `KFI9XXA` becomes `KF19XXA`, `LL590NH` becomes `LL59ONH`.
  Reads that cannot be a UK plate, such as foreign plates, are kept exactly as read.
- **Plates are voted, not guessed.** Every read of a vehicle's plate is kept. The plate is shown only
  when (see `src/lpr/utils/voting.py`):
  - at least `plates.min_reads` reads have the winning length;
  - those reads carry at least `plates.min_agreement` of all read confidence;
  - at every character position, the winning character beats the runner-up by `plates.min_char_margin`
    of the vote. A 2-to-1 split is not enough, and each vote is weighted by the recognizer's confidence
    in that character, so one clear `O` outweighs two blurred `0`s.
  Until then the vehicle shows `reading...`. A shown plate changes only if a different reading wins with
  more support, and it goes back to `reading...` if later reads split a character evenly.
- **One plate, one vehicle on screen.** If two vehicles in view ever agree on the same plate, only the one
  with more evidence shows it.
- **Reading budget.** At most `plates.max_reads_per_frame` plates are read per frame: vehicles without a
  plate first, largest plates first. Vehicles with a plate are re-read every `plates.reread_every`
  frames to confirm it.

Each frame's results also go to Insight as JSON on `metadata_port + channel`, type `licence-plates`:

```json
{"vehicles": [{"id": 7, "label": "car", "plate": "LM17VWR", "reads": 9, "bbox": [812.0, 430.5, 402.0, 310.0]}], "plates_total": 4}
```

`plate` is `null` while the vehicle is still being read.

## Results

Measured on a Modalix DevKit (platform 3.0.1, Neat 0.6.2) on the packaged clip:

| Measure | Value |
| --- | --- |
| Frames | 1,112 (37.1 s, 1920x1080 at 30 fps) |
| Plates shown | 12, all correct (checked by eye against the video) |
| Frames showing one plate on two vehicles | 0 |
| Vehicles whose plate changed after it was shown | 0 |
| Vehicle ids carried across the scene cut | 0 |
| Frames with vehicles that show at least one plate | 934 of 1,108 |
| Throughput, every frame processed (`runtime.realtime: false`) | about 15–18 fps |
| Live (`runtime.realtime: true`) | 16–24 fps processed, skipping frames to keep up with the 30 fps clip; 10 of the 12 plates read |
| Model time per frame | vehicles 7.8 ms, plates 11.8 ms, plus about 20 ms per plate read (one to three recognizer calls) |

Single plate reads are often imperfect (look-alike characters, a dropped character). The tracking, the
format correction and the vote are what make the shown plates right. Model choices and accuracy:
[models/README.md](models/README.md).

## Configuration

All settings are in [`configs/config.yaml`](configs/config.yaml). Paths are relative to the directory the
app is started from (the repository root).

| Key | Default | Meaning |
| --- | --- | --- |
| `models.vehicle.path` | [YOLO26m](models/yolo26m_w8a8_mpk.tar.gz) | Vehicle detector |
| `models.vehicle.classes` | `car, motorcycle, bus, truck` | COCO classes tracked as vehicles |
| `models.plate.path` | [YOLO11s plate](models/license_plate_yolo11s_w16a16_mpk.tar.gz) | Plate detector |
| `models.plate.decode` | `yolov8` | Box decode of the plate detector (`yolov8` for YOLOv8/YOLO11, `yolo26`) |
| `models.ocr.path`<br>`dictionary` | [PP-OCRv4 plate](models/plate_ocr_ppocrv4_bf16_mpk.tar.gz)<br>[`en_dict.txt`](models/en_dict.txt) | Plate reader and its characters |
| `source.type` | `video_file` | `video_file` or `rtsp` |
| `source.video_path` | [sample clip](assets/samples/demo_license_plate_recognition_input.mp4) | Input clip |
| `source.loop` | `false` | Replay the video file when it ends |
| `source.rtsp.url`<br>`.codec`<br>`.tcp`<br>`.latency_ms` | placeholder<br>`h264`<br>`true`<br>`200` | Live stream settings |
| `detection.vehicle_score_threshold`<br>`plate_score_threshold` | `0.35`<br>`0.35` | Minimum detection confidence |
| `detection.nms_iou`<br>`max_detections` | `0.5`<br>`100` | NMS overlap and detections kept |
| `tracking.*` | see file | Track start/confirm score, IoU and centre-distance matching, missing-frame tolerance |
| `tracking.max_size_ratio`<br>`max_predict_frames`<br>`center_distance_max_missing`<br>`max_jump` | 1.5<br>5<br>2<br>0.6 | Identity guards: a track never jumps to a vehicle of a different size, a hidden vehicle must reappear where it was, and a track whose box jumps anyway loses its plate and is read again. Together they keep a plate from being carried onto another car |
| `plates.min_plate_width` | `60` | Plates narrower than this (pixels) are not read |
| `plates.max_reads_per_frame`<br>`reread_every` | `6`<br>`5` | Reading budget per frame, and re-read interval for vehicles with a plate |
| `plates.min_reads`<br>`min_agreement`<br>`min_char_margin` | `3`<br>`0.6`<br>`0.34` | When a plate may be shown (see above) |
| `plates.min_read_conf` | `0.6` | Reads with a lower mean character confidence are ignored |
| `plates.format` | `uk` | `uk`: in reads that can be a UK `AB12 CDE` plate, fix look-alikes by position (`1`/`I`, `0`/`O`, ...); other reads are kept as read. `any`: no correction |
| `plates.min_length`<br>`max_length` | `5`<br>`10` | Plausible plate length, characters; shorter reads are usually half a plate |
| `plates.window` | `40` | Newest reads kept per vehicle |
| `plates.format_weight` | `3.0` | Vote weight of a read that is a whole plate of the expected format |
| `output.dir`<br>`save_every` | `output`<br>`0` | Save every Nth annotated frame as `frame_*.jpg`; `0` = off |
| `output.show_panel` | `true` | List of plates read, top right |
| `output.insight.host` | `<insight-host-ip>` | **Must be set** |
| `output.insight.channel` | `0` | Insight channel |
| `output.insight.video_port`<br>`metadata_port` | `9000`<br>`9100` | UDP port bases (plus channel) |
| `output.insight.bitrate_kbps` | `6000` | H.264 bitrate of the output video |
| `runtime.frames` | `0` | Frame limit; `0` = until the file ends (or forever for RTSP) |
| `runtime.realtime` | `true` | Play files at their frame rate; `false` runs as fast as possible |
| `runtime.profile` | `false` | Print per-stage timing every 100 frames |

To record the annotated output as a video, set `output.save_every: 1` and join the frames, for example
`ffmpeg -framerate 30 -pattern_type glob -i 'output/frame_*.jpg' -c:v libx264 -pix_fmt yuv420p out.mp4`.
Each run clears existing `frame_*.jpg` files in `output.dir`.

## Test

On a host (no DevKit), the unit tests cover the reading vote and its ambiguity rules, plate-to-vehicle
assignment, CTC decoding, two-line plates, the recognizer input, configuration rules, drawing and
metadata:

```sh
pip install -r requirements-dev.txt
python3 -m pytest -m unit
```

On the DevKit, the end-to-end test runs the app on the sample clip and checks against `testing.e2e` in
the config: the expected plates are read, no frame shows one plate on two vehicles, and no vehicle's
plate flips back and forth.

```sh
pip install pytest
python3 -m pytest -m e2e
```

## Repository layout

```text
.
├── configs/config.yaml        All settings
├── src/lpr/                   Python app (main.py) and its tracker, plate, voting and video reader modules
├── models/                    Compiled MPKs, label and character files, model licenses, README
├── scripts/                   Export and compile the plate detector and plate reader
├── assets/samples/            demo_license_plate_recognition_input.mp4 and its source note
├── docs/                      README clip (images/) and the full output video (videos/)
├── .github/workflows/ci.yml   Host checks: Python syntax, unit tests, shellcheck
└── tests/                     Python unit and e2e tests, helpers
```

To rebuild the models, see [models/README.md](models/README.md).

## Troubleshooting

- **Results change after `pip install`:** a PyPI OpenCV (`opencv-python`) was installed into `~/pyneat`
  and shadows the DevKit's OpenCV. Remove it with `pip uninstall opencv-python`.
- **`output.insight.host must be set to the Insight host address`:** set it in `configs/config.yaml`.
- **Vehicles stay on `reading...`:** their plates are too small, blurred or seen too briefly to agree.
  Move the camera closer or use a higher resolution. Lowering `plates.min_reads` or
  `plates.min_char_margin` shows plates sooner but allows more misreads.
- **Plates of non-UK formats:** the reader knows Latin letters and digits, so most European plates read;
  only the UK `AB12 CDE` format gets a space added on screen.
- **`failed to probe RTSP frame size and rate`:** confirm the URL plays from the DevKit and that
  `source.rtsp.tcp` matches the server.

## Third-party notices

The vehicle and plate detectors are Ultralytics models (GNU AGPL-3.0), the plate reader is PaddleOCR
PP-OCRv4 (Apache-2.0), and the sample clip is from Pexels. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Release status: [RELEASE.md](RELEASE.md).
