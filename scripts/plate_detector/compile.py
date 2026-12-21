#!/usr/bin/env python3
"""Quantize and compile the cut YOLO11s licence-plate ONNX into a Modalix MPK (SiMa Model Compiler 3.0.0).

Same recipe as the registry yolo11s/yolov8n_obb compile.py: onnx_source -> load_model(gen2_target) ->
quantize -> compile(deployable=True, compress=True). Also saves the quantized net (.sima) for host-side
accuracy checks with Model.execute().

  python compile.py --model ../onnx/license_plate_yolo11s_heads.onnx \
      --precision w8a8 --calibration ../../work/data/calibration.npz --output-dir ..
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import tarfile
from pathlib import Path, PurePosixPath

import numpy as np
from afe.apis.defines import (
    BiasCorrectionType,
    HistogramMSEMethod,
    InputName,
    RequantizationMode,
    SkipCalibration,
    bfloat16_scheme,
    default_quantization,
    gen2_target,
    quantization_scheme,
)
from afe.apis.loaded_net import load_model
from afe.apis.model import L2CachingMode
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from sima_utils.data.data_generator import DataGenerator

from common import IMAGE_SIZE, INPUT, INPUT_SHAPE, OUTPUT_SHAPES, OUTPUTS, to_float

MODEL_ID = "license_plate_yolo11s"
COMPILER_VERSION = "3.0.0"
CALIBRATION_BINS = 2048
INPUT_BYTES = {INPUT: math.prod(INPUT_SHAPE) * 4}
OUTPUT_BYTES = [math.prod(OUTPUT_SHAPES[name]) * 4 for name in OUTPUTS]


def quantization(precision: str):
    int8_weights = quantization_scheme(asymmetric=False, per_channel=True, bits=8)
    if precision == "w8a8":
        config = (
            default_quantization.with_activation_quantization(
                quantization_scheme(asymmetric=True, per_channel=False, bits=8))
            .with_weight_quantization(int8_weights)
            .with_calibration(HistogramMSEMethod(CALIBRATION_BINS))
            .with_bias_correction(BiasCorrectionType.REGULAR)
        )
    elif precision == "w16a16":
        config = (default_quantization.with_activation_quantization(bfloat16_scheme())
                  .with_weight_quantization(bfloat16_scheme()))
    elif precision == "w8a16":
        config = (default_quantization.with_activation_quantization(bfloat16_scheme())
                  .with_weight_quantization(int8_weights)
                  .with_calibration(SkipCalibration())
                  .with_bias_correction(BiasCorrectionType.NONE))
    else:
        raise ValueError(precision)
    return config.with_requantization_mode(RequantizationMode.sima).with_per_token_quant(precision == "w8a16")


def audit_mpk(archive: Path) -> dict:
    with tarfile.open(archive, "r:gz") as stream:
        members = stream.getmembers()
        for m in members:
            p = PurePosixPath(m.name)
            if p.is_absolute() or ".." in p.parts or m.issym() or m.islnk():
                raise RuntimeError(f"unsafe MPK member {m.name}")
        names = [m.name for m in members]
        manifests = [n for n in names if n.endswith("_mpk.json")]
        if len(manifests) != 1:
            raise RuntimeError(f"expected one manifest, got {manifests}")
        manifest = json.load(stream.extractfile(manifests[0]))
    elfs = [n for n in names if n.endswith(".elf")]
    plugins = sorted(manifest.get("plugins", []), key=lambda i: i.get("sequence", 0))
    mla = [p for p in plugins if str(p.get("processor", "")).upper() == "MLA"]
    host = [p for p in plugins if str(p.get("processor", "")).upper() in {"A65", "APU"}]
    sos = [n for n in names if n.endswith(".so") or ".so." in n]
    if len(elfs) != 1 or len(mla) != 1 or host or sos:
        raise RuntimeError(f"invalid MPK: MLA={len(mla)} ELF={len(elfs)} host={len(host)} so={sos}")
    if str(manifest.get("model_sdk_version")) != COMPILER_VERSION:
        raise RuntimeError(f"compiler mismatch {manifest.get('model_sdk_version')}")
    inputs = {n.get("name"): n.get("size") for n in manifest.get("input_nodes", [])}
    if inputs != INPUT_BYTES:
        raise RuntimeError(f"input interface mismatch {inputs}")
    terminal = plugins[-1]
    outputs = [n.get("size") for n in terminal.get("output_nodes", [])]
    kernel = str(terminal.get("config_params", {}).get("kernel", ""))
    if kernel != "pass_through" or outputs != OUTPUT_BYTES:
        raise RuntimeError(f"output interface mismatch {kernel} {outputs}")
    return {"plugins": [(p.get("name"), p.get("processor")) for p in plugins],
            "outputs": [n.get("name") for n in terminal.get("output_nodes", [])]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--precision", choices=["w8a8", "w16a16", "w8a16"], required=True)
    parser.add_argument("--calibration", type=Path, help="calibration.npz from calibration.py (w8a8 only)")
    parser.add_argument("--output-dir", type=Path, required=True, help="plate_detector/ (MPK goes here)")
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    if args.precision == "w8a8":
        if args.calibration is None:
            parser.error("w8a8 needs --calibration")
        samples = to_float(np.load(args.calibration)["images"])  # NHWC float32 in [0,1]
    else:
        samples = np.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    name = f"{MODEL_ID}_{args.precision}"
    build = (args.work_dir / "build" / name).resolve()
    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)

    importer = onnx_source(str(args.model.resolve()), shape_dict={INPUT: tuple(INPUT_SHAPE)}, layout="NCHW",
                           flexible_batch_size=True)
    loaded = load_model(importer, target=gen2_target)
    logging.info("Quantizing %s with %d sample(s)", args.precision, len(samples))
    quantized = loaded.quantize(
        calibration_data=convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): samples})),
        quantization_config=quantization(args.precision),
        model_name=name,
        log_level=logging.INFO,
    )
    quantized.save(model_name=name, output_directory=str(build / "quantized"))
    quantized.compile(output_path=str(build / "mpk"), batch_size=1, compress=True, log_level=logging.INFO,
                      tessellate_parameters=None, l2_caching_mode=L2CachingMode.NONE, deployable=True)
    archives = sorted((build / "mpk").glob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one MPK, found {archives}")
    info = audit_mpk(archives[0])
    logging.info("MPK audit ok: %s", info)
    dest = args.output_dir.resolve() / archives[0].name
    shutil.copyfile(archives[0], dest)
    logging.info("Compiled MPK: %s", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
