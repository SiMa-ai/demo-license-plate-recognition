"""Licence-plate recognition on SiMa.ai Modalix: tracks vehicles and reads their plates.

Per frame, on the MLA: a COCO YOLO26 finds vehicles, a YOLO11 plate detector finds plates, and a
PP-OCRv4 recognizer reads each plate crop. On the host: vehicles are tracked across frames, each plate
is assigned to the vehicle that contains it, and every vehicle's reads are voted into one plate that is
shown only once it is unambiguous (see utils/voting.py). The annotated video and per-frame results
stream to Insight.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import yaml
from utils.tracker import ObjectTracker, TrackerConfig
from utils.voting import PlateRegistry, VoteConfig

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"
LETTERBOX_PAD = 114
PULL_TIMEOUT_MS = 5000
METADATA_TYPE = "licence-plates"
GREEN = (20, 255, 57)
AMBER = (0, 191, 255)
WHITE = (255, 255, 255)
PLATE_YELLOW = (0, 220, 255)
GREY = (170, 170, 170)
DECODE_TYPES = ("yolov8", "yolo26")

cv2 = None
np = None
pyneat = None
plates = None
scene = None
FrameReader = None


@dataclass(frozen=True)
class AppConfig:
    vehicle_model_path: str
    vehicle_labels_path: str
    vehicle_classes: tuple[str, ...]
    plate_model_path: str
    plate_decode: str
    ocr_model_path: str
    ocr_dict_path: str
    source_type: str
    video_path: str
    loop: bool
    rtsp_url: str
    rtsp_codec: str
    rtsp_tcp: bool
    rtsp_latency_ms: int
    vehicle_score_threshold: float
    plate_score_threshold: float
    nms_iou: float
    max_detections: int
    high_score_threshold: float
    match_iou_threshold: float
    max_center_distance: float
    max_missing_frames: int
    min_confirmed_hits: int
    max_size_ratio: float
    max_predict_frames: int
    center_distance_max_missing: int
    max_jump: float
    min_plate_width: int
    plate_format: str
    max_reads_per_frame: int
    reread_every: int
    votes: VoteConfig
    output_dir: str
    save_every: int
    show_panel: bool
    insight_host: str
    insight_channel: int
    insight_video_port: int
    insight_metadata_port: int
    insight_bitrate_kbps: int
    frames: int
    realtime: bool
    profile: bool


def load_runtime_dependencies() -> None:
    global cv2, np, pyneat, plates, scene, FrameReader
    if pyneat is not None:
        return
    for path in glob.glob("/usr/lib/python3*/dist-packages"):
        if path not in sys.path:
            sys.path.insert(0, path)
    import cv2 as cv2_module
    import numpy as np_module
    import pyneat as pyneat_module
    from utils import plates as plates_module
    from utils import scene as scene_module
    from utils.frame_reader import FrameReader as reader_class

    cv2, np, pyneat, plates, FrameReader = cv2_module, np_module, pyneat_module, plates_module, reader_class
    scene = scene_module


def time_ms() -> float:
    return time.perf_counter() * 1000.0


# ----------------------------------------------------------------------------- configuration


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Licence-plate recognition: track vehicles and read their plates")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-config-only", action="store_true")
    return parser.parse_args(argv)


def section(raw: dict, key: str) -> dict:
    value = raw.get(key) or {}
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def typed(raw: dict, key: str, kind, default, name: str):
    value = raw.get(key, default)
    if value is None:
        return default
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if kind is int and isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if not isinstance(value, kind):
        raise ValueError(f"{name} must be {kind.__name__}")
    return value


def load_app_config(path: Path) -> AppConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("config must be a mapping")
    models = section(raw, "models")
    vehicle, plate, ocr = section(models, "vehicle"), section(models, "plate"), section(models, "ocr")
    source, rtsp = section(raw, "source"), section(section(raw, "source"), "rtsp")
    detection, tracking = section(raw, "detection"), section(raw, "tracking")
    reading, output = section(raw, "plates"), section(raw, "output")
    insight, runtime = section(output, "insight"), section(raw, "runtime")
    classes = vehicle.get("classes", ["car", "motorcycle", "bus", "truck"])
    if not isinstance(classes, list) or not classes or not all(isinstance(c, str) and c for c in classes):
        raise ValueError("models.vehicle.classes must be a non-empty list of names")
    votes = VoteConfig(
        min_reads=typed(reading, "min_reads", int, 3, "plates.min_reads"),
        min_agreement=typed(reading, "min_agreement", float, 0.6, "plates.min_agreement"),
        min_char_margin=typed(reading, "min_char_margin", float, 0.34, "plates.min_char_margin"),
        min_read_conf=typed(reading, "min_read_conf", float, 0.6, "plates.min_read_conf"),
        min_length=typed(reading, "min_length", int, 5, "plates.min_length"),
        max_length=typed(reading, "max_length", int, 10, "plates.max_length"),
        window=typed(reading, "window", int, 40, "plates.window"),
        format_weight=typed(reading, "format_weight", float, 3.0, "plates.format_weight"),
    )
    cfg = AppConfig(
        vehicle_model_path=typed(vehicle, "path", str, "", "models.vehicle.path"),
        vehicle_labels_path=typed(vehicle, "labels", str, "", "models.vehicle.labels"),
        vehicle_classes=tuple(classes),
        plate_model_path=typed(plate, "path", str, "", "models.plate.path"),
        plate_decode=typed(plate, "decode", str, "yolov8", "models.plate.decode"),
        ocr_model_path=typed(ocr, "path", str, "", "models.ocr.path"),
        ocr_dict_path=typed(ocr, "dictionary", str, "", "models.ocr.dictionary"),
        source_type=typed(source, "type", str, "video_file", "source.type"),
        video_path=typed(source, "video_path", str, "", "source.video_path"),
        loop=typed(source, "loop", bool, False, "source.loop"),
        rtsp_url=typed(rtsp, "url", str, "", "source.rtsp.url"),
        rtsp_codec=typed(rtsp, "codec", str, "h264", "source.rtsp.codec"),
        rtsp_tcp=typed(rtsp, "tcp", bool, True, "source.rtsp.tcp"),
        rtsp_latency_ms=typed(rtsp, "latency_ms", int, 200, "source.rtsp.latency_ms"),
        vehicle_score_threshold=typed(detection, "vehicle_score_threshold", float, 0.35,
                                      "detection.vehicle_score_threshold"),
        plate_score_threshold=typed(detection, "plate_score_threshold", float, 0.35, "detection.plate_score_threshold"),
        nms_iou=typed(detection, "nms_iou", float, 0.5, "detection.nms_iou"),
        max_detections=typed(detection, "max_detections", int, 100, "detection.max_detections"),
        high_score_threshold=typed(tracking, "high_score_threshold", float, 0.45, "tracking.high_score_threshold"),
        match_iou_threshold=typed(tracking, "match_iou_threshold", float, 0.2, "tracking.match_iou_threshold"),
        max_center_distance=typed(tracking, "max_center_distance", float, 1.5, "tracking.max_center_distance"),
        max_missing_frames=typed(tracking, "max_missing_frames", int, 20, "tracking.max_missing_frames"),
        min_confirmed_hits=typed(tracking, "min_confirmed_hits", int, 3, "tracking.min_confirmed_hits"),
        max_size_ratio=typed(tracking, "max_size_ratio", float, 1.5, "tracking.max_size_ratio"),
        max_predict_frames=typed(tracking, "max_predict_frames", int, 5, "tracking.max_predict_frames"),
        center_distance_max_missing=typed(tracking, "center_distance_max_missing", int, 2,
                                          "tracking.center_distance_max_missing"),
        max_jump=typed(tracking, "max_jump", float, 0.6, "tracking.max_jump"),
        min_plate_width=typed(reading, "min_plate_width", int, 60, "plates.min_plate_width"),
        plate_format=typed(reading, "format", str, "uk", "plates.format"),
        max_reads_per_frame=typed(reading, "max_reads_per_frame", int, 6, "plates.max_reads_per_frame"),
        reread_every=typed(reading, "reread_every", int, 5, "plates.reread_every"),
        votes=votes,
        output_dir=typed(output, "dir", str, "output", "output.dir"),
        save_every=typed(output, "save_every", int, 0, "output.save_every"),
        show_panel=typed(output, "show_panel", bool, True, "output.show_panel"),
        insight_host=typed(insight, "host", str, "", "output.insight.host"),
        insight_channel=typed(insight, "channel", int, 0, "output.insight.channel"),
        insight_video_port=typed(insight, "video_port", int, 9000, "output.insight.video_port"),
        insight_metadata_port=typed(insight, "metadata_port", int, 9100, "output.insight.metadata_port"),
        insight_bitrate_kbps=typed(insight, "bitrate_kbps", int, 6000, "output.insight.bitrate_kbps"),
        frames=typed(runtime, "frames", int, 0, "runtime.frames"),
        realtime=typed(runtime, "realtime", bool, True, "runtime.realtime"),
        profile=typed(runtime, "profile", bool, False, "runtime.profile"),
    )
    validate_config(cfg)
    return cfg


def validate_config(cfg: AppConfig) -> None:
    for name, value in (("models.vehicle.path", cfg.vehicle_model_path), ("models.vehicle.labels", cfg.vehicle_labels_path),
                        ("models.plate.path", cfg.plate_model_path), ("models.ocr.path", cfg.ocr_model_path),
                        ("models.ocr.dictionary", cfg.ocr_dict_path)):
        if not value:
            raise ValueError(f"{name} must be set")
    if cfg.plate_decode not in DECODE_TYPES:
        raise ValueError(f"models.plate.decode must be one of {', '.join(DECODE_TYPES)}")
    if cfg.source_type not in ("video_file", "rtsp"):
        raise ValueError("source.type must be video_file or rtsp")
    if cfg.source_type == "video_file" and not cfg.video_path:
        raise ValueError("source.video_path must be set for a video_file source")
    if cfg.source_type == "rtsp":
        if not cfg.rtsp_url.startswith("rtsp://") or "<" in cfg.rtsp_url:
            raise ValueError("source.rtsp.url must be an rtsp:// URL")
        if cfg.rtsp_codec not in ("h264", "h265"):
            raise ValueError("source.rtsp.codec must be h264 or h265")
        if cfg.rtsp_latency_ms < 0:
            raise ValueError("source.rtsp.latency_ms must be >= 0")
    for name, value in (("detection.vehicle_score_threshold", cfg.vehicle_score_threshold),
                        ("detection.plate_score_threshold", cfg.plate_score_threshold),
                        ("detection.nms_iou", cfg.nms_iou),
                        ("tracking.match_iou_threshold", cfg.match_iou_threshold)):
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if not cfg.vehicle_score_threshold <= cfg.high_score_threshold <= 1.0:
        raise ValueError("tracking.high_score_threshold must be in [detection.vehicle_score_threshold, 1]")
    if cfg.max_detections < 1:
        raise ValueError("detection.max_detections must be >= 1")
    if cfg.max_center_distance < 0 or cfg.max_missing_frames < 0 or cfg.min_confirmed_hits < 1:
        raise ValueError("tracking.max_center_distance and max_missing_frames must be >= 0, min_confirmed_hits >= 1")
    if not math.isfinite(cfg.max_size_ratio) or not (cfg.max_size_ratio == 0.0 or cfg.max_size_ratio >= 1.0):
        raise ValueError("tracking.max_size_ratio must be 0 (off) or >= 1")
    if cfg.max_predict_frames < 0 or cfg.center_distance_max_missing < -1:
        raise ValueError("tracking.max_predict_frames must be >= 0 and center_distance_max_missing >= -1")
    if not math.isfinite(cfg.max_jump) or cfg.max_jump < 0:
        raise ValueError("tracking.max_jump must be >= 0 (0 = off)")
    if cfg.min_plate_width < 8:
        raise ValueError("plates.min_plate_width must be >= 8")
    if cfg.plate_format not in ("uk", "any"):
        raise ValueError("plates.format must be uk or any")
    if cfg.max_reads_per_frame < 1:
        raise ValueError("plates.max_reads_per_frame must be >= 1")
    if cfg.reread_every < 1:
        raise ValueError("plates.reread_every must be >= 1")
    cfg.votes.validate()
    if not cfg.output_dir:
        raise ValueError("output.dir must be set")
    if cfg.save_every < 0:
        raise ValueError("output.save_every must be >= 0")
    if not cfg.insight_host or cfg.insight_host.startswith("<"):
        raise ValueError("output.insight.host must be set to the Insight host address")
    if cfg.insight_channel < 0:
        raise ValueError("output.insight.channel must be >= 0")
    for name, port in (("video_port", cfg.insight_video_port), ("metadata_port", cfg.insight_metadata_port)):
        if not 1 <= port + cfg.insight_channel <= 65535:
            raise ValueError(f"output.insight.{name} plus channel must be a UDP port between 1 and 65535")
    if cfg.insight_video_port == cfg.insight_metadata_port:
        raise ValueError("output.insight.video_port and metadata_port must differ")
    if cfg.insight_bitrate_kbps < 1:
        raise ValueError("output.insight.bitrate_kbps must be >= 1")
    if cfg.frames < 0:
        raise ValueError("runtime.frames must be >= 0")


def load_labels(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"labels file does not exist: {path}")
    labels = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not labels:
        raise ValueError(f"labels file is empty: {path}")
    return labels


def class_ids(labels: list[str], names, setting: str) -> set[int]:
    missing = [name for name in names if name not in labels]
    if missing:
        raise ValueError(f"{setting} names labels the model does not have: {', '.join(missing)}")
    return {labels.index(name) for name in names}


# ----------------------------------------------------------------------------- model I/O


def parse_boxes(payload: bytes, img_w: int, img_h: int, num_classes: int) -> list[dict]:
    """BoxDecode payload: uint32 count, then count x (int32 x, y, w, h, float32 score, int32 class)."""
    if len(payload) < 4:
        raise RuntimeError("bbox payload too small")
    count = struct.unpack_from("<I", payload, 0)[0]
    if count > (len(payload) - 4) // 24:
        raise RuntimeError("bbox payload count exceeds its size")
    boxes = []
    for index in range(count):
        x, y, w, h, score, class_id = struct.unpack_from("<iiiifi", payload, 4 + 24 * index)
        x1, y1 = max(0.0, min(float(x), img_w)), max(0.0, min(float(y), img_h))
        x2, y2 = max(0.0, min(float(x + w), img_w)), max(0.0, min(float(y + h), img_h))
        if x2 <= x1 or y2 <= y1 or not 0 <= class_id < num_classes:
            continue
        boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": float(score), "class_id": int(class_id)})
    return boxes


def build_detector(model_path: str, decode: str, num_classes: int, score_threshold: float, cfg: AppConfig):
    """YOLO detector with on-device letterbox, normalization and box decode. Input frames are BGR."""
    opt = pyneat.ModelOptions()
    opt.preprocess.kind = pyneat.InputKind.Image
    opt.preprocess.enable = pyneat.AutoFlag.On
    opt.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.BGR
    opt.preprocess.resize.enable = pyneat.AutoFlag.On
    opt.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
    opt.preprocess.resize.pad_value = LETTERBOX_PAD
    opt.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
    opt.decode_type = pyneat.BoxDecodeType.YoloV26 if decode == "yolo26" else pyneat.BoxDecodeType.YoloV8
    opt.num_classes = num_classes
    opt.score_threshold = score_threshold
    opt.nms_iou_threshold = cfg.nms_iou
    opt.top_k = cfg.max_detections
    return pyneat.Model(model_path, opt)


def build_recognizer(model_path: str):
    """PP-OCRv4 recognizer. The host makes the 48x320 RGB input (utils/plates.rec_input); Neat only
    scales to [0, 1] and quantizes. The model folds Paddle's normalization into its first layers."""
    opt = pyneat.ModelOptions()
    opt.preprocess.kind = pyneat.InputKind.Image
    opt.preprocess.enable = pyneat.AutoFlag.On
    opt.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.RGB
    opt.preprocess.input_max_width = plates.REC_W
    opt.preprocess.input_max_height = plates.REC_H
    opt.preprocess.input_max_depth = 3
    opt.preprocess.resize.mode = pyneat.ResizeMode.Stretch  # 1:1, the input is already model-sized.
    opt.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
    return pyneat.Model(model_path, opt)


def iter_tensors(obj):
    if obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from iter_tensors(item)
        return
    if isinstance(obj, pyneat.Tensor):
        yield obj
        return
    if getattr(obj, "tensor", None) is not None:
        yield obj.tensor
    for t in getattr(obj, "tensors", None) or []:
        yield t
    for child in getattr(obj, "fields", None) or []:
        yield from iter_tensors(child)


def logits_from_output(obj, classes: int):
    """The recognizer's [T, C] CTC logits from its output."""
    for t in iter_tensors(obj):
        arr = np.asarray(t.to_numpy(copy=False))
        if arr.size % classes == 0 and arr.size >= classes:
            return arr.astype(np.float32, copy=False).reshape(-1, classes)
    raise RuntimeError("recognizer output has no [steps, classes] logits tensor")


def bgr_tensor(frame):
    return pyneat.Tensor.from_numpy(frame, copy=False, image_format=pyneat.PixelFormat.BGR,
                                    memory=pyneat.TensorMemory.EV74)


def rgb_tensor(image):
    return pyneat.Tensor.from_numpy(np.ascontiguousarray(image), copy=True, image_format=pyneat.PixelFormat.RGB)


# ----------------------------------------------------------------------------- sources and Insight


class VideoFileSource:
    """Decodes in a separate process so decoding overlaps inference."""

    def __init__(self, cfg: AppConfig) -> None:
        path = cfg.video_path
        if not Path(path).is_file():
            raise FileNotFoundError(f"source video does not exist: {path}")
        capture = cv2.VideoCapture(path)
        ok, first = capture.read()
        fps = capture.get(cv2.CAP_PROP_FPS)
        capture.release()
        if not ok:
            raise RuntimeError(f"failed to read source video: {path}")
        self.fps = fps if math.isfinite(fps) and fps > 0 else 30.0
        self.reader = FrameReader(path, first.shape, cfg.loop)
        self.realtime = cfg.realtime
        self.start = time.monotonic()
        self.index = 0
        self.description = f"video_file={path}"

    def start_clock(self) -> None:
        """Start the clip's clock now (after the models are loaded), at the frame already read."""
        self.start = time.monotonic() - self.index / self.fps

    def read(self):
        frame = self.reader.read()
        if self.realtime:
            # Live pacing: wait if ahead of the clip's clock, skip frames if behind, like a camera would.
            due = int((time.monotonic() - self.start) * self.fps)
            while frame is not None and self.index < due:
                frame = self.reader.read()
                self.index += 1
            wait = self.start + self.index / self.fps - time.monotonic()
            if frame is not None and wait > 0:
                time.sleep(wait)
        if frame is None:
            return None, -1
        pts_ns = round(self.index * 1e9 / self.fps)
        self.index += 1
        return frame, pts_ns

    def close(self) -> None:
        self.reader.close()


class RtspSource:
    """Decodes the stream in a Neat graph; the host takes the newest frame each time."""

    def __init__(self, cfg: AppConfig) -> None:
        self.url = cfg.rtsp_url
        width, height, fps = self.probe(cfg)
        opt = pyneat.RtspDecodedInputOptions()
        opt.url = cfg.rtsp_url
        opt.tcp = cfg.rtsp_tcp
        opt.latency_ms = cfg.rtsp_latency_ms
        opt.insert_queue = True
        opt.decoder_raw_output = True
        opt.codec = pyneat.RtspCodec.H265 if cfg.rtsp_codec == "h265" else pyneat.RtspCodec.H264
        opt.source_fps = fps
        opt.auto_caps_from_stream = cfg.rtsp_codec == "h264"
        opt.dec_width, opt.dec_height = width, height
        opt.fallback_h264_width, opt.fallback_h264_height = width, height
        opt.output_caps.enable = True
        opt.output_caps.format = pyneat.Format.NV12
        opt.output_caps.width, opt.output_caps.height, opt.output_caps.fps = width, height, fps
        self.graph = pyneat.Graph("rtsp_source")
        self.graph.add(pyneat.groups.rtsp_decoded_input(opt))
        self.graph.add(pyneat.nodes.output("frame", pyneat.OutputOptions.latest()))
        run_options = pyneat.RunOptions()
        run_options.preset = pyneat.RunPreset.Realtime
        run_options.overflow_policy = pyneat.OverflowPolicy.KeepLatest
        self.run = self.graph.build(run_options)
        self.fps = float(fps)
        self.description = f"rtsp={cfg.rtsp_url} {width}x{height}@{fps}"

    @staticmethod
    def probe(cfg: AppConfig) -> tuple[int, int, int]:
        key = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
        previous = os.environ.get(key)
        os.environ[key] = f"rtsp_transport;{'tcp' if cfg.rtsp_tcp else 'udp'}"
        try:
            capture = cv2.VideoCapture(cfg.rtsp_url, cv2.CAP_FFMPEG)
        finally:
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        if not capture.isOpened():
            raise RuntimeError(f"failed to open RTSP source: {cfg.rtsp_url}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = int(round(capture.get(cv2.CAP_PROP_FPS) or 0))
        capture.release()
        if width <= 0 or height <= 0 or fps <= 0:
            raise RuntimeError(f"failed to probe RTSP frame size and rate: {cfg.rtsp_url}")
        return width, height, fps

    def read(self):
        sample = self.run.pull("frame", PULL_TIMEOUT_MS)
        if sample is None:
            raise RuntimeError(f"timed out waiting for an RTSP frame from {self.url}")
        tensor = next(iter_tensors(sample), None)
        if tensor is None or not tensor.is_nv12():
            raise RuntimeError("RTSP source returned a frame that is not NV12")
        width = int(tensor.width() if callable(tensor.width) else tensor.width)
        height = int(tensor.height() if callable(tensor.height) else tensor.height)
        payload = tensor.contiguous().copy_payload_bytes()
        planes = np.frombuffer(payload, dtype=np.uint8)[: width * height * 3 // 2]
        return cv2.cvtColor(planes.reshape(height * 3 // 2, width), cv2.COLOR_YUV2BGR_NV12), int(sample.pts_ns)

    def close(self) -> None:
        self.run.close()


def build_video_sender(cfg: AppConfig, fps: float, width: int, height: int):
    """Encodes the frames the host pushes and sends them to Insight."""
    output_fps = max(1, round(fps))
    input_options = pyneat.InputOptions()
    input_options.payload_type = pyneat.PayloadType.Image
    input_options.format = pyneat.Format.BGR
    input_options.width, input_options.height, input_options.depth = width, height, 3
    input_options.fps_n, input_options.fps_d = output_fps, 1
    input_options.do_timestamp = False  # Keep each frame's source timestamp for Insight's metadata pairing.
    encode = pyneat.SimaEncodeOptions()
    encode.fps = output_fps
    sender = pyneat.VideoSenderOptions.from_raw(encode)
    sender.host = cfg.insight_host
    sender.channel = cfg.insight_channel
    sender.video_port_base = cfg.insight_video_port
    sender.encoder.bitrate_kbps = cfg.insight_bitrate_kbps
    graph = pyneat.Graph("insight_video")
    graph.add(pyneat.nodes.input(input_options))
    graph.add(pyneat.groups.video_sender(sender))
    seed = pyneat.Tensor.from_numpy(np.zeros((height, width, 3), np.uint8), copy=True,
                                    image_format=pyneat.PixelFormat.BGR, memory=pyneat.TensorMemory.CPU)
    return graph, graph.build([seed]), sender.video_port


def push_frame(run, frame, pts_ns: int, frame_id: int) -> None:
    tensor = pyneat.Tensor.from_numpy(frame, copy=True, image_format=pyneat.PixelFormat.BGR,
                                      memory=pyneat.TensorMemory.CPU)
    sample = pyneat.make_tensor_sample("", tensor)
    sample.payload_type = pyneat.PayloadType.Image
    sample.media_type = "video/x-raw"
    sample.format = sample.payload_tag = "BGR"
    sample.pts_ns = pts_ns
    sample.frame_id = frame_id
    if not run.push([sample]):
        raise RuntimeError("Insight video push failed")


# ----------------------------------------------------------------------------- drawing and results


@dataclass(frozen=True)
class VehicleView:
    track_id: int
    label: str
    box: tuple[float, float, float, float]
    plate: str | None          # locked plate text, or None while still reading
    plate_box: tuple[float, float, float, float] | None
    reads: int


def _overlaps(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def draw_tag(frame, text: str, box, color, placed: list, scale: float = 0.7,
             thickness: int = 2) -> tuple[int, int, int, int]:
    """Label above the box, or inside its top, or below it: the first spot in the frame that does not
    cover an earlier label."""
    x1, y1, _x2, y2 = (int(v) for v in box)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    h = th + base + 8
    rows = [t for t in (y1 - h, y1, y2) if 0 <= t and t + h <= frame.shape[0]] or [max(0, y1)]
    top = next((t for t in rows if not any(_overlaps((x1, t, x1 + tw + 10, t + h), p) for p in placed)), rows[0])
    rect = (x1, top, x1 + tw + 10, top + h)
    cv2.rectangle(frame, rect[:2], rect[2:], color, cv2.FILLED)
    cv2.putText(frame, text, (x1 + 5, top + th + 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness,
                cv2.LINE_AA)
    placed.append(rect)
    return rect


def vehicle_state(view: VehicleView) -> str:
    """read: plate shown; reading: a plate is in view or being voted on; vehicle: no plate to read yet."""
    if view.plate:
        return "read"
    return "reading" if view.plate_box is not None or view.reads > 0 else "vehicle"


def vehicle_caption(view: VehicleView) -> str:
    state = vehicle_state(view)
    if state == "read":
        return f"#{view.track_id} {view.label}  {plates.format_plate(view.plate)}"
    if state == "reading":
        return f"#{view.track_id} {view.label}  reading..."
    return f"#{view.track_id} {view.label}"


# Per state: box colour, box thickness, tag scale, tag text thickness. Vehicles with nothing to read stay
# in the background so the plates stand out.
STYLE = {"read": (GREEN, 3, 0.7, 2), "reading": (AMBER, 2, 0.6, 2), "vehicle": (GREY, 1, 0.45, 1)}
DRAW_ORDER = {"vehicle": 0, "reading": 1, "read": 2}


def draw_frame(frame, views: list[VehicleView], log: list[tuple[str, int, int]], fps: float, show_panel: bool) -> None:
    ordered = sorted(views, key=lambda v: DRAW_ORDER[vehicle_state(v)])
    for view in ordered:
        color, thickness, _scale, _text = STYLE[vehicle_state(view)]
        x1, y1, x2, y2 = (int(v) for v in view.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        if view.plate_box is not None:
            px1, py1, px2, py2 = (int(v) for v in view.plate_box)
            cv2.rectangle(frame, (px1, py1), (px2, py2), WHITE, 2, cv2.LINE_AA)
    placed: list = []
    for view in reversed(ordered):              # plates first, so they get the best label spots
        color, _thickness, scale, text = STYLE[vehicle_state(view)]
        draw_tag(frame, vehicle_caption(view), view.box, color, placed, scale, text)
    if show_panel and log:
        draw_panel(frame, log, fps)


def draw_panel(frame, log: list[tuple[str, int, int]], fps: float, rows: int = 8) -> None:
    """Top-right list of the most recent plates read: plate, vehicle id, time first shown."""
    entries = log[-rows:][::-1]
    width, line = 330, 38
    x0, y0 = frame.shape[1] - width - 16, 16
    height = 48 + line * len(entries)
    roi = frame[y0:y0 + height, x0:x0 + width]       # darken only the panel's own area
    roi[:] = (roi.astype(np.uint16) * 7 // 20 + 13).astype(np.uint8)
    cv2.putText(frame, f"Plates read: {len(log)}", (x0 + 14, y0 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2,
                cv2.LINE_AA)
    for i, (text, track_id, first_frame) in enumerate(entries):
        y = y0 + 48 + i * line
        cv2.rectangle(frame, (x0 + 12, y + 4), (x0 + 182, y + line - 4), PLATE_YELLOW, cv2.FILLED)
        cv2.putText(frame, plates.format_plate(text), (x0 + 20, y + line - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, f"#{track_id}  {first_frame / fps:5.1f}s", (x0 + 192, y + line - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)


def frame_metadata(views: list[VehicleView], plates_total: int) -> str:
    return json.dumps({
        "vehicles": [{"id": v.track_id, "label": v.label, "plate": v.plate, "reads": v.reads,
                      "bbox": [round(v.box[0], 1), round(v.box[1], 1), round(v.box[2] - v.box[0], 1),
                               round(v.box[3] - v.box[1], 1)]} for v in views],
        "plates_total": plates_total,
    }, separators=(",", ":"))


class Profile:
    def __init__(self, enabled: bool, interval: int = 100) -> None:
        self.enabled, self.interval = enabled, interval
        self.reset()

    def reset(self) -> None:
        self.frames, self.start_ms = 0, time_ms()
        self.totals = {"read": 0.0, "detect": 0.0, "ocr": 0.0, "track": 0.0, "publish": 0.0}
        self.ocr_calls = 0

    def add(self, ocr_calls: int = 0, **stages: float) -> None:
        if not self.enabled:
            return
        for key, value in stages.items():
            self.totals[key] += value
        self.ocr_calls += ocr_calls
        self.frames += 1
        if self.frames >= self.interval:
            self.flush()

    def flush(self) -> None:
        if not self.enabled or self.frames == 0:
            return
        elapsed = time_ms() - self.start_ms
        stages = " ".join(f"avg_{k}_ms={v / self.frames:.2f}" for k, v in self.totals.items())
        print(f"[profile] frames={self.frames} fps={self.frames * 1000.0 / elapsed:.1f} "
              f"ocr_calls_per_frame={self.ocr_calls / self.frames:.2f} {stages}", flush=True)
        self.reset()


# ----------------------------------------------------------------------------- main loop


def new_tracker(cfg: AppConfig) -> ObjectTracker:
    return ObjectTracker(TrackerConfig(
        high_score_threshold=cfg.high_score_threshold,
        new_track_threshold=cfg.high_score_threshold,
        match_iou_threshold=cfg.match_iou_threshold,
        max_center_distance=cfg.max_center_distance,
        max_missing_frames=cfg.max_missing_frames,
        min_confirmed_hits=cfg.min_confirmed_hits,
        center_distance_enabled=True,
        max_size_ratio=cfg.max_size_ratio,
        max_predict_frames=cfg.max_predict_frames,
        center_distance_max_missing=cfg.center_distance_max_missing,
    ))


def jumped(previous, box, max_jump: float) -> bool:
    """True if a track's box moved more than `max_jump` box diagonals, or changed size by more than half,
    since its previous frame: the tracker has most likely moved the id onto another vehicle."""
    if max_jump <= 0:
        return False
    d0 = math.hypot(previous[2] - previous[0], previous[3] - previous[1])
    d1 = math.hypot(box[2] - box[0], box[3] - box[1])
    shift = math.hypot((box[0] + box[2] - previous[0] - previous[2]) / 2, (box[1] + box[3] - previous[1] - previous[3]) / 2)
    return shift > max_jump * max(d0, d1) or max(d0, d1) > 1.5 * max(1.0, min(d0, d1))


def box_iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def vote_labels(votes: dict[int, dict[str, int]], boxes: dict, detections: list[dict], labels: list[str]) -> None:
    """Count, per track, the class of the detection that overlaps it most this frame."""
    for tid, box in boxes.items():
        best = max(detections, key=lambda d: box_iou(box, (d["x1"], d["y1"], d["x2"], d["y2"])), default=None)
        if best is not None and box_iou(box, (best["x1"], best["y1"], best["x2"], best["y2"])) >= 0.5:
            name = labels[best["class_id"]]
            counts = votes.setdefault(tid, {})
            counts[name] = counts.get(name, 0) + 1


def track_label(votes: dict[int, dict[str, int]], tid: int) -> str:
    counts = votes.get(tid)
    return max(sorted(counts), key=counts.get) if counts else "vehicle"


def plates_to_read(assigned: dict, registry: PlateRegistry, last_read: dict[int, int], index: int,
                   cfg: AppConfig) -> list[int]:
    """Which vehicles' plates to read this frame, within the per-frame OCR budget.

    Vehicles without a locked plate come first (largest plate first, as it reads best); vehicles with a
    locked plate are re-read every `reread_every` frames so a wrong lock can still be outvoted.
    """
    unlocked, locked = [], []
    for tid, (pbox, _score) in assigned.items():
        if pbox[2] - pbox[0] < cfg.min_plate_width:
            continue
        evidence = registry.tracks.get(tid)
        is_locked = evidence is not None and evidence.locked is not None
        if is_locked and index - last_read.get(tid, -10**9) < cfg.reread_every:
            continue
        (locked if is_locked else unlocked).append((-(pbox[2] - pbox[0]), tid))
    return [tid for _w, tid in sorted(unlocked) + sorted(locked)][: cfg.max_reads_per_frame]


def run_app(cfg: AppConfig) -> int:
    vehicle_labels = load_labels(Path(cfg.vehicle_labels_path))
    vehicle_ids = class_ids(vehicle_labels, cfg.vehicle_classes, "models.vehicle.classes")
    charset = plates.load_charset(cfg.ocr_dict_path)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob("frame_*.jpg"):
        stale.unlink()
    with contextlib.ExitStack() as cleanup:
        source = VideoFileSource(cfg) if cfg.source_type == "video_file" else RtspSource(cfg)
        cleanup.callback(source.close)
        frame, pts_ns = source.read()
        if frame is None:
            raise RuntimeError("source returned no frames")
        return stream(cfg, cleanup, source, frame, pts_ns, vehicle_labels, vehicle_ids, charset, output_dir)


def stream(cfg: AppConfig, cleanup, source, frame, pts_ns, vehicle_labels, vehicle_ids, charset,
           output_dir: Path) -> int:
    height, width = frame.shape[:2]
    route, run_options = pyneat.ModelRouteOptions(), pyneat.RunOptions()
    vehicle_model = build_detector(cfg.vehicle_model_path, "yolo26", len(vehicle_labels),
                                   cfg.vehicle_score_threshold, cfg)
    plate_model = build_detector(cfg.plate_model_path, cfg.plate_decode, 1, cfg.plate_score_threshold, cfg)
    ocr_model = build_recognizer(cfg.ocr_model_path)
    vehicle_detector = vehicle_model.build([bgr_tensor(frame)], route_options=route, run_options=run_options)
    cleanup.callback(vehicle_detector.close)
    plate_detector = plate_model.build([bgr_tensor(frame)], route_options=route, run_options=run_options)
    cleanup.callback(plate_detector.close)
    seed = rgb_tensor(np.full((plates.REC_H, plates.REC_W, 3), plates.REC_PAD, np.uint8))
    reader = ocr_model.build([seed], route_options=route, run_options=run_options)
    cleanup.callback(reader.close)
    _video_graph, video_run, video_port = build_video_sender(cfg, source.fps, width, height)
    cleanup.callback(video_run.close)
    metadata_options = pyneat.MetadataSenderOptions()
    metadata_options.host = cfg.insight_host
    metadata_options.channel = cfg.insight_channel
    metadata_options.metadata_port_base = cfg.insight_metadata_port
    metadata_sender = pyneat.MetadataSender(metadata_options)
    print(f"source: {source.description} frame={width}x{height}@{source.fps:g}")
    if hasattr(source, "start_clock"):
        source.start_clock()
    print(f"streaming to Insight: {cfg.insight_host} video={video_port} "
          f"metadata={metadata_sender.metadata_port()}", flush=True)

    tracker, registry, cuts = new_tracker(cfg), PlateRegistry(cfg.votes), scene.SceneCuts()
    labels_by_track: dict[int, dict[str, int]] = {}
    last_read: dict[int, int] = {}
    last_box: dict[int, tuple[int, tuple]] = {}   # track id -> (frame, box) when last seen
    log: list[tuple[str, int, int]] = []       # (plate, track id, first frame shown)
    logged: set[str] = set()
    profile = Profile(cfg.profile)
    read_ms, index = 0.0, 0

    def read_line(line) -> list:
        out = reader.run([rgb_tensor(plates.rec_input(line))])
        return plates.plate_chars(plates.ctc_decode(logits_from_output(out, len(charset)), charset))

    def read_plate(crop) -> list:
        """Best reading of one plate crop (one line, or two lines joined), corrected to the plate format."""
        candidates = [[c for line in lines for c in read_line(line)] for lines in plates.plate_readings(crop)]
        best = max(candidates, key=lambda chars: plates.read_rank(chars, cfg.plate_format))
        return plates.normalize(best, cfg.plate_format)

    try:
        while frame is not None:
            t0 = time_ms()
            tensor = bgr_tensor(frame)
            vehicle_out = vehicle_detector.run([tensor])
            plate_out = plate_detector.run([tensor])
            if not vehicle_out or not plate_out:
                raise RuntimeError("a detector returned no output")
            vehicles = [b for b in parse_boxes(vehicle_out[0].copy_payload_bytes(), width, height, len(vehicle_labels))
                        if b["class_id"] in vehicle_ids]
            plate_boxes = [((b["x1"], b["y1"], b["x2"], b["y2"]), b["score"])
                           for b in parse_boxes(plate_out[0].copy_payload_bytes(), width, height, 1)]
            t1 = time_ms()

            if cuts(frame):
                # New shot: no vehicle carries over, so neither does any id or plate evidence.
                tracker.clear()
            # One class for the tracker, so a vehicle that flickers between car and truck keeps its id.
            tracks = tracker.update([dict(b, class_id=0) for b in vehicles], index)
            boxes = {t.track_id: (t.x1, t.y1, t.x2, t.y2) for t in tracks}
            for tid, box in boxes.items():
                previous = last_box.get(tid)
                if previous is not None and index - previous[0] <= 3 and jumped(previous[1], box, cfg.max_jump):
                    # Never carry a plate to another vehicle: read this one afresh.
                    registry.drop(tid)
                    last_read.pop(tid, None)
                last_box[tid] = (index, box)
            vote_labels(labels_by_track, boxes, vehicles, vehicle_labels)
            assigned = plates.assign_plates(boxes, plate_boxes)
            t2 = time_ms()

            todo = plates_to_read(assigned, registry, last_read, index, cfg)
            for tid in todo:
                crop = plates.crop_plate(frame, assigned[tid][0])
                if crop is not None:
                    chars = read_plate(crop)
                    registry.add_read(tid, chars, plates.fits_format(chars, cfg.plate_format))
                    last_read[tid] = index
            t3 = time_ms()

            active = tracker.active_ids()
            registry.forget(active)
            for tid in [t for t in labels_by_track if t not in active]:
                labels_by_track.pop(tid, None)
                last_read.pop(tid, None)
                last_box.pop(tid, None)
            shown = registry.shown(set(boxes), index)
            for tid in sorted(boxes):
                text = shown.get(tid)
                if text and text not in logged:
                    logged.add(text)
                    log.append((text, tid, index))
            views = [VehicleView(tid, track_label(labels_by_track, tid), boxes[tid], shown.get(tid),
                                 assigned.get(tid, (None, 0.0))[0], registry.reads_for(tid)) for tid in sorted(boxes)]
            draw_frame(frame, views, log, source.fps, cfg.show_panel)
            push_frame(video_run, frame, pts_ns, index)
            metadata_sender.send_metadata(METADATA_TYPE, frame_metadata(views, len(log)), pts_ns // 1_000_000, str(index))
            if cfg.save_every > 0 and index % cfg.save_every == 0:
                saved = output_dir / f"frame_{index:06d}.jpg"
                if not cv2.imwrite(str(saved), frame):
                    raise RuntimeError(f"failed to write frame: {saved}")
            t4 = time_ms()
            profile.add(ocr_calls=len(todo), read=read_ms, detect=t1 - t0, track=t2 - t1, ocr=t3 - t2, publish=t4 - t3)
            index += 1
            if cfg.frames > 0 and index >= cfg.frames:
                break
            frame, pts_ns = source.read()
            read_ms = time_ms() - t4
    finally:
        profile.flush()

    plates_read = ", ".join(plates.format_plate(text) for text, _tid, _f in log)
    print(f"Done: {index} frames, {len(log)} plates read: {plates_read}")
    return 0 if index > 0 else 3


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        if not args.config.is_file():
            print(f"Error: config file not found: {args.config}", file=sys.stderr)
            return 2
        cfg = load_app_config(args.config)
        if args.validate_config_only:
            print(f"Config validated: {args.config} (source={cfg.source_type})")
            return 0
        load_runtime_dependencies()
        return run_app(cfg)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"[ERR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
