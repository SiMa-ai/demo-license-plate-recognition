# Release readiness

This checklist tracks what is needed to show the demo to customers from a clean DevKit.

## Available

- Python application: vehicle tracking, plate-to-vehicle assignment, two-way (one- or two-line) plate
  reading, UK-format correction and a voting rule that shows a plate only when its reads agree.
- Compiled models in `models/`: YOLO26m COCO (Model Browser, w8a8), YOLO11s plate detector (w16a16) and
  PP-OCRv4 English recognizer (BF16), with checksums and rebuild notes.
- A 37-second sample clip of London traffic (Pexels license), with sources and checksums.
- Host unit tests (CI) and a DevKit end-to-end test.

## Verified

On a Modalix DevKit with platform 3.0.1 (B2798) and Neat 0.6.2:

- Configuration check and Python run on the sample clip, with every frame processed and in live pacing.
- `pytest -m e2e` passes: all 12 expected plates read, no frame shows one plate on two vehicles, and no
  vehicle's plate flips.
- The 12 plates shown were checked by eye against the video.

## Before a customer demo

- Confirm the first-party source license with IT/legal; none has been assigned. Keep the Ultralytics
  AGPL-3.0 notice (both detectors) and the Apache-2.0 notices (recognizer, vendored sima-neat/apps
  helpers).
- Confirm the author credit of the second Pexels clip (pexels.com/video/3207257) in a browser; the Pexels
  license does not require attribution.
- Watch the output live in Insight on the demo network.
- For a live camera, test the RTSP source with the actual camera and codec. Plates need to be at least
  about 80 pixels wide to read well.

Known limits: live, the app processes about 16–24 fps of a 1080p stream and skips frames to keep up, so
vehicles seen only briefly may stay on `reading...`. The format correction knows UK plates; other
countries' plates are shown as read. There is no C++ version yet.
