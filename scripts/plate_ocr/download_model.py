#!/usr/bin/env python3
"""Download the PP-OCRv4 English recognizer ONNX and check its sha256.

Source: Hugging Face tobiichioriguchi/en_PP-OCRv4_mobile_rec_onnx, file inference.onnx, an ONNX
conversion of PaddlePaddle's official en_PP-OCRv4_mobile_rec inference model (Apache-2.0).

    python3 download_model.py --output work/inference.onnx
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/tobiichioriguchi/en_PP-OCRv4_mobile_rec_onnx/resolve/main/inference.onnx"
SHA256 = "75e3265c26f9685818aaf0a41d380c888d3692810d8a15ffd4f1576de809dd58"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--url", default=URL)
    a = p.parse_args()
    out = a.output
    if not (out.is_file() and sha256(out) == SHA256):
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        with urllib.request.urlopen(a.url) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(out)
    digest = sha256(out)
    if digest != SHA256:
        raise SystemExit(f"sha256 mismatch for {out}: {digest} (expected {SHA256})")
    print(f"{out}  sha256 {digest}  OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
