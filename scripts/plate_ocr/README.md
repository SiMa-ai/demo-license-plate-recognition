# Rebuilding the plate OCR model (PP-OCRv4 English recognizer, BF16)

These scripts rebuild `plate_ocr_ppocrv4_bf16_mpk.tar.gz` from the upstream ONNX model. This is
the number-plate reader of the demo.

The model is PaddleOCR **PP-OCRv4 English mobile rec** (`en_PP-OCRv4_mobile_rec`, SVTR-LCNet +
CTC, Apache-2.0). The ONNX is the conversion of the official PaddleX inference model published as
`tobiichioriguchi/en_PP-OCRv4_mobile_rec_onnx` on Hugging Face. The weights are not retrained.

## Environment

Run every step in the **SiMa Model Compiler 3.0.0** Python environment, where `afe` imports and
the `mla-masm` assembler is on `PATH`.

- In an interactive shell, `activate-model-compiler` sets this up.
- In a script, source the compiler's `bin/activate` and add its `site-packages` (and
  `site-packages/tvm`) to `PYTHONPATH` and `LD_LIBRARY_PATH`.

The environment needs `onnx`, `onnxsim`, `onnxruntime`, `numpy` and `opencv-python`; the Model
Compiler 3.0.0 environment ships all of them. Use its **onnxsim 0.4.x**: with onnxsim 0.7 the graph
simplifies differently, and the surgery's SVTR-neck pattern match fails with an `AssertionError`.

## Steps

```bash
python3 download_model.py --output work/inference.onnx
python3 graph_surgery_rec.py --input work/inference.onnx --output work/rec_10x.onnx
python3 compile.py --model work/rec_10x.onnx --output-dir work/build_bf16
```

1. `download_model.py` downloads
   `https://huggingface.co/tobiichioriguchi/en_PP-OCRv4_mobile_rec_onnx/resolve/main/inference.onnx`
   and checks its sha256. If the file is already there and matches, it is not downloaded again.
2. `graph_surgery_rec.py` makes the graph MLA-ready. Every change is exact; the file's docstring
   lists each pass. In short:
   - the input shape is fixed at 1x3x48x320;
   - the BGR swap and the `(x/255-0.5)/0.5` normalisation are folded into the first Conv;
   - the SVTR neck is rebuilt in 4D with an attention that uses no MatMul;
   - the CTC head becomes a 1x1 Conv, and the final Softmax is dropped.

   It then compares the new graph with the original on 50 inputs. These are random images by
   default; pass `--validate-images DIR` to use real crops. It fails if the softmax outputs
   differ by more than 1e-3. It needs `surgery_helpers.py` in the same folder.
3. `compile.py` quantizes to BF16 (w16a16) with Model Compiler 3.0.0 and compiles for Modalix.
   It writes `work/build_bf16/plate_ocr_ppocrv4_bf16_mpk.tar.gz`. BF16 needs no calibration
   data. This step takes about 7 minutes and up to about 4 GB of RAM.

## Expected outputs

| File | sha256 |
|---|---|
| `work/inference.onnx` | `75e3265c26f9685818aaf0a41d380c888d3692810d8a15ffd4f1576de809dd58` |
| `work/rec_10x.onnx` | `63417a3618f7ac702b15f857e6d51045ba9581654f9018418e06d8e7f943b7e8` |
| `plate_ocr_ppocrv4_bf16_stage1_mla.elf` (inside the MPK) | `68889dfb4720d4d9613ea3c8fa6fb1c9f8c8a6f6050edfadfc19eb9ac4475d05` (reference build, see note) |

The `.tar.gz` file itself is not byte-reproducible because it stores file times. To check a
rebuild, extract it with `tar xzf` and compare the `.elf` against the table above.

Note: steps 1 and 2 of this kit were run and reproduce `rec_10x.onnx` byte for byte. The
`.elf` hash comes from the reference build of the demo's MPK, which used the same compiler calls
and the same BF16 schemes; that build's quantize call got one real plate crop instead of the zero
sample used here. `compile.py` itself has not been run yet. Because BF16 derives no ranges from
data, the `.elf` is expected to match, but this has not been confirmed.

## Model contract

| | |
|---|---|
| Input | `image`, float32 NHWC `[1, 48, 320, 3]`, RGB in [0, 1] |
| Preprocessing | Resize the plate crop to height 48, keeping its aspect ratio. The width is `min(320, ceil(48*w/h))`, with bilinear interpolation. Right-pad to 320 with grey value 128, then divide by 255. |
| Output | float32 `[1, 40, 97, 1]`: 40 time steps x 97 CTC logits, no softmax |
| Decode | Greedy CTC: take the argmax at each step, merge repeats, and drop class 0 (blank). Class `i` maps to line `i-1` of PaddleOCR's `en_dict.txt` (95 printable ASCII characters + space). |
| On device | EV74 cast to bf16, then one MLA segment (the whole network), then EV74 slice + cast back to fp32 |
