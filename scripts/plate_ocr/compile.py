#!/usr/bin/env python3
"""Compile the surgered PP-OCRv4 English recognizer (rec_10x.onnx) to a Modalix BF16 MPK.

Run inside the SiMa Model Compiler 3.0.0 environment (see README.md):

    python3 compile.py --model work/rec_10x.onnx --output-dir work/build_bf16

Writes <output-dir>/plate_ocr_ppocrv4_bf16_mpk.tar.gz (plus the quantized .sima files).
Precision w16a16: bfloat16 weights and activations, so no calibration data is needed; the
quantize API still takes an iterable, so one zero sample is passed.

Model contract: input "image" float32 NHWC [1, 48, 320, 3], RGB in [0, 1] (aspect-preserving
resize to height 48, right-pad to 320 with grey 128, /255); output float32 [1, 40, 97, 1] CTC
logits (blank = class 0).
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from afe.apis.defines import CalibrationMethod, QuantizationParams, bfloat16_scheme, gen2_target
from afe.apis.loaded_net import load_model
from afe.apis.model import Model as AfeModel
from afe.core.utils import convert_data_generator_to_iterable
from afe.ir.tensor_type import ScalarType
from afe.load.importers.general_importer import onnx_source
from sima_utils.data.data_generator import DataGenerator

LOG = logging.getLogger("plate_ocr.compile")
INPUT_NAME = "image"
SHAPE = (1, 3, 48, 320)
NAME = "plate_ocr_ppocrv4_bf16"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True, help="rec_10x.onnx from graph_surgery_rec.py")
    p.add_argument("--output-dir", type=Path, required=True, help="new or empty build directory")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    out = a.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        p.error(f"output directory is not empty: {out}")
    importer = onnx_source(str(a.model.expanduser().resolve()), {INPUT_NAME: SHAPE}, {INPUT_NAME: ScalarType.float32})
    loaded = load_model(importer, target=gen2_target)
    sample = np.zeros((1, SHAPE[2], SHAPE[3], SHAPE[1]), dtype=np.float32)  # NHWC
    data = convert_data_generator_to_iterable(DataGenerator({INPUT_NAME: sample}))
    quantized = loaded.quantize(
        data,
        QuantizationParams(
            calibration_method=CalibrationMethod.from_str("mse"),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        ),
        model_name=NAME,
    )
    quantized.save(model_name=NAME, output_directory=str(out))
    saved = AfeModel.load(model_name=f"{NAME}.sima", network_directory=str(out))
    saved.compile(output_path=str(out))
    archives = sorted(out.glob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one MPK in {out}, found {archives}")
    LOG.info("MPK: %s", archives[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
