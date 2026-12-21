#!/usr/bin/env python3
"""
Graph surgery for the PP-OCRv4 English recognizer (SVTR-LCNet) -> SiMa MLA-ready ONNX ("10x").

rec.onnx (en_PP-OCRv4_mobile_rec, Paddle2ONNX) is dynamic in batch and width, expects
BGR normalized to [-1,1], and its SVTR neck runs Linear/LayerNorm/attention on 3D
[1, T, C] token tensors. The MLA compiler only maps 4D, batch-1 tensors (3D MatMuls
lower to batch-flattening reshapes that fall back to EV74/APU and fail the flexible-
batch check), rejects MatMul between two activations ("nn.batch_matmul: Unsupported")
and only supports Softmax over the channel axis. So the neck is rebuilt in 4D NCHW with
an attention that uses no MatMul. Every pass is exact (no change to the math), verified
by --validate; the result maps 100% to the MLA:

  1. Static shape     pin input to 1x3xHxW and run onnxsim.
  2. Input contract   RGB in [0,1]: BGR->RGB swap and the x2 scale fold into the first
                      Conv; the -0.5 shift stays as one Add (exact at the padded border).
  3. Affine fold      PP-LCNetV3 Mul(s)->Add(b) pairs fold into producer/consumer Convs
                      (surgery_helpers.py, shared with the PP-OCRv4 det surgery).
  4. HardSwish        HardSigmoid(1/6, 0.5)(x) * x  ->  HardSwish(x).
  5. GAP rewrite      GlobalAveragePool -> ReduceMean(axes=[2,3]).
  6. Unsqueeze/Squeeze  identity pair after the backbone pool removed.
  7. 4D SVTR neck     tokens stay [1, C, 1, T]: Linear -> 1x1 Conv, LayerNorm -> ReduceMean
                      over channels with x * Pow(var+eps, -0.5) (Sqrt is int8-only).
                      Attention (h heads of dh, C = h*dh) with constant 0/1 conv weights:
                        Kflat, Vflat = Reshape(k|v) [1, C*T, 1, 1]          channel (c, j)
                        Qrep   = GroupConv(q, ones, group=C) [1, C*T, 1, T]  q[c,i] over j
                        S_h    = Conv(Split_h(Qrep * Kflat), sum over d)  [1, T(j), 1, T(i)]
                        A      = Concat_h(Softmax(S_h, axis=1))  -- channel-axis softmax
                        Arep   = GroupConv(A, ones, group=h) [1, C*T, 1, T]  A[h,j,i] over d
                        out    = GroupConv(Arep * Vflat, sum over j, group=C) [1, C, 1, T]
                      (the [1,C*T,1,1] x [1,C*T,1,T] products are the SE-block broadcast the
                      MLA already runs in the backbone). The 1/sqrt(dh) scale folds into Q.
  8. 4D CTC head      Squeeze -> Transpose -> MatMul -> Add -> Softmax  becomes
                      1x1 Conv -> Transpose to [1, 1, T, classes]. With one channel the
                      NCHW and NHWC layouts are byte-identical, so the host reads the
                      logits the same way whatever layout the runtime returns. The final
                      Softmax is dropped (argmax is unchanged; the host softmax gives scores).
  9. Rename I/O       "image" (1x3xHxW RGB 0..1) -> "logits" (1x1xTxC, T = W/8).
"""
from __future__ import annotations

import argparse
import collections
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import helper
from onnxsim import simplify

from surgery_helpers import (
    G,
    attr,
    drop_unused_initializers,
    pass_fold_affine_into_consumer_convs,
    pass_fold_affine_into_producer_conv,
    pass_gap_to_reducemean,
    rename_io,
)

REC_H, REC_W = 48, 320
PAD_VALUE = 128  # mid-grey right padding == 0.0 in Paddle's [-1, 1] input space


def _uid(gr: G, base: str) -> str:
    names = {o for n in gr.g.node for o in n.output} | set(gr.init)
    k, name = 0, base
    while name in names:
        k += 1
        name = f"{base}_{k}"
    return name


def _const(gr: G, base: str, value, dtype=np.float32) -> str:
    name = _uid(gr, base)
    gr.g.initializer.append(onnx.numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
    gr.init[name] = gr.g.initializer[-1]
    return name


class Emitter:
    """Appends freshly named nodes to a list (inserted into the graph in one go)."""

    def __init__(self, gr: G, prefix: str):
        self.gr, self.prefix, self.nodes, self.k = gr, prefix, [], 0

    def __call__(self, op, inputs, **attrs):
        self.k += 1
        out = _uid(self.gr, f"{self.prefix}_{op.lower()}_{self.k}")
        self.nodes.append(helper.make_node(op, inputs, [out], name=out, **attrs))
        self.gr.prod[out] = self.nodes[-1]  # reserve the name for _uid
        return out

    def const(self, base, value, dtype=np.float32):
        return _const(self.gr, f"{self.prefix}_{base}", value, dtype)


# ---------------------------------------------------------------- passes
def pass_input_contract(gr: G, input_name: str) -> int:
    """BGR, (x/255 - 0.5)/0.5  ->  RGB in [0,1]:  conv(2*(x_rgb - 0.5)) with channels swapped."""
    first = gr.cons[input_name]
    assert len(first) == 1 and first[0].op_type == "Conv", "expected a single Conv on the input"
    conv = first[0]
    w = gr.arr(conv.input[1])  # [Cout, 3(BGR), kh, kw]
    gr.set_arr(conv.input[1], w[:, ::-1, :, :] * 2.0)
    shift = _const(gr, "input_shift", np.full((1, 3, 1, 1), -0.5))
    centered = _uid(gr, "input_centered")
    gr.g.node.insert(0, helper.make_node("Add", [input_name, shift], [centered], name="input_shift_add"))
    conv.input[0] = centered
    gr.refresh()
    return 1


def pass_hardsigmoid_mul(gr: G) -> int:
    """HardSigmoid(alpha=1/6, beta=0.5)(x) * x == x * clip(x+3, 0, 6) / 6 == HardSwish(x)."""
    fused = 0
    for hsig in [n for n in gr.g.node if n.op_type == "HardSigmoid"]:
        if not (np.isclose(attr(hsig, "alpha", 0.2), 1 / 6) and np.isclose(attr(hsig, "beta", 0.5), 0.5)):
            continue
        x = hsig.input[0]
        mul = gr.single_consumer(hsig.output[0])
        if mul is None or mul.op_type != "Mul" or x not in mul.input:
            continue
        idx = list(gr.g.node).index(mul)
        gr.g.node.insert(idx, helper.make_node("HardSwish", [x], [mul.output[0]], name=f"hardswish_{fused}"))
        gr.g.node.remove(mul)
        gr.g.node.remove(hsig)
        gr.refresh()
        fused += 1
    return fused


def pass_unsqueeze_squeeze(gr: G) -> int:
    removed = 0
    for us in [n for n in gr.g.node if n.op_type == "Unsqueeze"]:
        sq = gr.single_consumer(us.output[0])
        if sq is None or sq.op_type != "Squeeze" or attr(us, "axes") != attr(sq, "axes"):
            continue
        src = us.input[0]
        gr.bypass(sq, us.output[0])
        gr.bypass(us, src)
        removed += 1
    return removed


def _between(gr: G, start: str, stop: str) -> list:
    """Nodes reachable from tensor `start` up to and including the producer of `stop`."""
    seen, todo, out = set(), [start], []
    while todo:
        t = todo.pop()
        if t == stop:
            continue
        for n in gr.cons.get(t, []):
            if id(n) in seen:
                continue
            seen.add(id(n))
            out.append(n)
            todo.extend(n.output)
    return out


def _linear(gr: G, matmul) -> tuple[np.ndarray, np.ndarray]:
    """(W[in, out], b[out]) of a MatMul(const) -> Add(const) linear layer."""
    w = gr.arr(matmul.input[1])
    add = gr.single_consumer(matmul.output[0])
    bname, _ = gr.const_input(add)
    return w, gr.arr(bname)


def _layernorms(gr: G, nodes) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """(eps, gamma, beta) of each decomposed LayerNorm, in graph order."""
    out = []
    for sq in [n for n in nodes if n.op_type == "Sqrt"]:
        add_eps = gr.prod[sq.input[0]]
        eps = float(gr.arr(gr.const_input(add_eps)[0]).reshape(-1)[0])
        div = gr.single_consumer(sq.output[0])
        mul = gr.single_consumer(div.output[0])
        add = gr.single_consumer(mul.output[0])
        out.append((eps, gr.arr(gr.const_input(mul)[0]), gr.arr(gr.const_input(add)[0])))
    return out


def pass_neck_4d(gr: G) -> int:
    """Rebuild the SVTR neck (between the [1,C,1,T] backbone tensor and the 4D re-entry) in 4D."""
    flat = [n for n in gr.g.node if n.op_type == "Reshape" and (gr.arr(n.input[1]) is not None)
            and gr.arr(n.input[1]).tolist()[:2] == [1, int(gr.arr(n.input[1])[1])] and gr.arr(n.input[1]).size == 3
            and int(gr.arr(n.input[1])[2]) == -1]
    back = [n for n in gr.g.node if n.op_type == "Transpose" and list(attr(n, "perm")) == [0, 3, 1, 2]]
    assert len(flat) == 1 and len(back) == 1, "SVTR neck entry/exit not found"
    x_in, x_out = flat[0].input[0], back[0].output[0]
    body = _between(gr, x_in, x_out)
    order = [n for n in gr.g.node if any(n is b for b in body)]  # graph (topological) order

    matmuls = [n for n in order if n.op_type == "MatMul" and gr.arr(n.input[1]) is not None]
    lns = _layernorms(gr, order)
    scales = [n for n in order if n.op_type == "Mul" and gr.const_input(n)[0] is not None
              and gr.arr(gr.const_input(n)[0]).size == 1]
    qkv_reshapes = [n for n in order if n.op_type == "Reshape" and gr.arr(n.input[1]).size == 5]
    blocks = len(qkv_reshapes)
    assert len(matmuls) == 4 * blocks and len(lns) == 2 * blocks + 1 and len(scales) == blocks
    heads, dh = int(gr.arr(qkv_reshapes[0].input[1])[3]), int(gr.arr(qkv_reshapes[0].input[1])[4])
    c = heads * dh
    inferred = onnx.shape_inference.infer_shapes(gr.m).graph.value_info
    shape = next([d.dim_value for d in v.type.tensor_type.shape.dim] for v in inferred if v.name == x_in)
    assert shape[:3] == [1, c, 1], f"unexpected neck input shape {shape}"
    tokens = shape[3]

    e = Emitter(gr, "svtr")

    def conv1x1(x, w, b, tag):  # w: [in, out] (MatMul layout)
        return e("Conv", [x, e.const(f"{tag}_w", w.T.reshape(w.shape[1], w.shape[0], 1, 1)),
                          e.const(f"{tag}_b", b)], kernel_shape=[1, 1])

    def layernorm(x, eps, gamma, beta, tag):
        mu = e("ReduceMean", [x], axes=[1], keepdims=1)
        d = e("Sub", [x, mu])
        var = e("ReduceMean", [e("Mul", [d, d])], axes=[1], keepdims=1)
        inv = e("Pow", [e("Add", [var, e.const(f"{tag}_eps", eps)]), e.const(f"{tag}_exp", -0.5)])
        y = e("Mul", [d, inv])
        y = e("Mul", [y, e.const(f"{tag}_g", gamma.reshape(1, -1, 1, 1))])
        return e("Add", [y, e.const(f"{tag}_b", beta.reshape(1, -1, 1, 1))])

    def swish(x):
        return e("Mul", [x, e("Sigmoid", [x])])

    t = tokens
    # Constant 0/1 conv weights of the MatMul-free attention (shared by every block).
    rep_q = e.const("rep_q", np.ones((c * t, 1, 1, 1)))                     # q[c,i] -> channel c*T+j
    sum_d = np.zeros((t, dh * t, 1, 1), np.float32)                          # one head: sum_d over (d, j) -> j
    for j in range(t):
        sum_d[j, j::t, 0, 0] = 1.0
    sum_d = e.const("sum_d", sum_d)
    head_split = e.const("head_split", [dh * t] * heads, np.int64)
    rep_a = np.zeros((dh * t, t, 1, 1), np.float32)                          # A[h,j,i] -> channel (h,d,j)
    for d in range(dh):
        rep_a[d * t + np.arange(t), np.arange(t), 0, 0] = 1.0
    rep_a = e.const("rep_a", np.tile(rep_a, (heads, 1, 1, 1)))
    sum_j = e.const("sum_j", np.ones((c, t, 1, 1)))                          # sum_j per channel c
    shp_flat = e.const("flat_shape", [1, c * t, 1, 1], np.int64)

    def attention(q, k, v):
        """softmax_j(sum_d q[h,d,i] k[h,d,j]) weighted sum of v, with tokens kept on W and no MatMul.

        Scores are computed per head as a [1, Tj, 1, Ti] conv output so the softmax over keys is a
        plain channel-axis softmax (the MLA supports no other softmax axis).
        """
        k_flat = e("Reshape", [k, shp_flat])                                  # [1, C*T, 1, 1]  (c, j)
        v_flat = e("Reshape", [v, shp_flat])
        q_rep = e("Conv", [q, rep_q], kernel_shape=[1, 1], group=c)          # [1, C*T, 1, T]
        prod = e("Mul", [q_rep, k_flat])
        parts = [_uid(gr, f"{prod}_h{i}") for i in range(heads)]
        e.nodes.append(helper.make_node("Split", [prod, head_split], parts, name=f"{prod}_split", axis=1))
        for p_ in parts:
            gr.prod[p_] = e.nodes[-1]
        probs = [e("Softmax", [e("Conv", [p_, sum_d], kernel_shape=[1, 1])], axis=1) for p_ in parts]
        a = e("Concat", probs, axis=1)                                        # [1, h*T, 1, T]  (h, j)
        a_rep = e("Conv", [a, rep_a], kernel_shape=[1, 1], group=heads)      # [1, C*T, 1, T]  (h, d, j)
        return e("Conv", [e("Mul", [a_rep, v_flat]), sum_j], kernel_shape=[1, 1], group=c)  # [1, C, 1, T]

    x = x_in  # [1, C, 1, T]
    for k in range(blocks):
        qkv, proj, fc1, fc2 = matmuls[4 * k: 4 * k + 4]
        scale = float(gr.arr(gr.const_input(scales[k])[0]).reshape(-1)[0])
        h = layernorm(x, *lns[2 * k], tag=f"b{k}_ln1")
        w, b = _linear(gr, qkv)
        o = attention(conv1x1(h, w[:, :c] * scale, b[:c] * scale, f"b{k}_q"),
                      conv1x1(h, w[:, c:2 * c], b[c:2 * c], f"b{k}_k"),
                      conv1x1(h, w[:, 2 * c:], b[2 * c:], f"b{k}_v"))
        x = e("Add", [x, conv1x1(o, *_linear(gr, proj), f"b{k}_proj")])
        h = layernorm(x, *lns[2 * k + 1], tag=f"b{k}_ln2")
        h = conv1x1(swish(conv1x1(h, *_linear(gr, fc1), f"b{k}_fc1")), *_linear(gr, fc2), f"b{k}_fc2")
        x = e("Add", [x, h])
    x = layernorm(x, *lns[-1], tag="norm")

    # Re-enter the original graph where the Transpose(0,3,1,2) produced the 4D tensor.
    for n in gr.cons[x_out]:
        for i, name in enumerate(n.input):
            if name == x_out:
                n.input[i] = x
    idx = list(gr.g.node).index(order[0])
    for n in body:
        gr.g.node.remove(n)
    for n in reversed(e.nodes):
        gr.g.node.insert(idx, n)
    gr.refresh()
    return blocks


def pass_head_4d(gr: G) -> int:
    """Squeeze(2) -> Transpose(0,2,1) -> MatMul -> Add [-> Softmax]  ==>  1x1 Conv -> Transpose(0,2,3,1)."""
    out = gr.g.output[0].name
    last = gr.prod[out]
    softmax = last if last.op_type == "Softmax" else None
    add = gr.prod[softmax.input[0]] if softmax else last
    mm = gr.prod[add.input[0]] if gr.prod.get(add.input[0]) is not None else gr.prod[add.input[1]]
    tr = gr.prod[mm.input[0]]
    sq = gr.prod[tr.input[0]]
    assert (add.op_type, mm.op_type, tr.op_type, sq.op_type) == ("Add", "MatMul", "Transpose", "Squeeze")
    w, b = _linear(gr, mm)
    e = Emitter(gr, "ctc_head")
    y = e("Conv", [sq.input[0], e.const("w", w.T.reshape(w.shape[1], w.shape[0], 1, 1)), e.const("b", b)],
          kernel_shape=[1, 1])                                                      # [1, classes, 1, T]
    e.nodes.append(helper.make_node("Transpose", [y], [out], name="ctc_head_out", perm=[0, 2, 3, 1]))
    old = [d.dim_value for d in gr.g.output[0].type.tensor_type.shape.dim]  # [1, T, classes]
    gr.g.output[0].CopyFrom(helper.make_tensor_value_info(out, onnx.TensorProto.FLOAT, [1, 1, old[-2], old[-1]]))
    idx = list(gr.g.node).index(sq)
    for n in [n for n in (sq, tr, mm, add, softmax) if n is not None]:
        gr.g.node.remove(n)
    for n in reversed(e.nodes):
        gr.g.node.insert(idx, n)
    gr.refresh()
    return 1


# ---------------------------------------------------------------- validation
def resize_pad(rgb: np.ndarray, rec_h: int = REC_H, rec_w: int = REC_W) -> np.ndarray:
    """Aspect-preserving resize to height rec_h, right-pad to rec_w with grey 128 (PaddleOCR
    RecResizeImg; the runtime preprocessing of the compiled model)."""
    import cv2

    h, w = rgb.shape[:2]
    new_w = min(rec_w, int(math.ceil(rec_h * w / float(h))))
    resized = cv2.resize(rgb, (max(new_w, 1), rec_h), interpolation=cv2.INTER_LINEAR)
    out = np.full((rec_h, rec_w, 3), PAD_VALUE, dtype=np.uint8)
    out[:, : resized.shape[1]] = resized
    return out


def ctc_indices(scores: np.ndarray) -> list[int]:
    """Greedy CTC over [T, C]: argmax, merge repeats, drop blank 0 (class indices, no charset)."""
    idx = scores.reshape(-1, scores.shape[-1]).argmax(axis=1)
    return [int(c) for k, c in enumerate(idx) if c != 0 and (k == 0 or c != idx[k - 1])]


def validation_inputs(image_dir: str | None, n: int, height: int, width: int) -> list[np.ndarray]:
    """uint8 RGB [H, W, 3] model inputs: resized/padded images from image_dir, else random crops."""
    if image_dir:
        import cv2

        paths = sorted(p for p in Path(image_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        return [resize_pad(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB), height, width) for p in paths[:n]]
    rng = np.random.default_rng(0)
    return [rng.integers(0, 256, (height, width, 3), dtype=np.uint8) for _ in range(n)]


def validate(base_path: str, new_path: str, inputs: list[np.ndarray]) -> float:
    """Compare the original graph (BGR, [-1,1], softmax output) with the surgered one (RGB [0,1], logits)."""
    import onnxruntime as ort

    base = ort.InferenceSession(base_path, providers=["CPUExecutionProvider"])
    new = ort.InferenceSession(new_path, providers=["CPUExecutionProvider"])
    bin_name = base.get_inputs()[0].name
    worst, same = 0.0, 0
    for rgb in inputs:
        x01 = rgb.astype(np.float32) / 255.0
        base_in = ((x01[:, :, ::-1] - 0.5) / 0.5).transpose(2, 0, 1)[None].copy()  # BGR [-1,1], Paddle
        new_in = x01.transpose(2, 0, 1)[None].copy()                               # RGB [0,1]
        p = base.run(None, {bin_name: base_in})[0][0]
        logits = new.run(None, {"image": new_in})[0].reshape(p.shape)
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        worst = max(worst, float(np.abs(p - e / e.sum(axis=1, keepdims=True)).max()))
        same += ctc_indices(p) == ctc_indices(logits)
    print(f"validate: {len(inputs)} inputs  max|softmax(base) - softmax(10x)|={worst:.2e}  "
          f"identical CTC decode={same}/{len(inputs)}")
    return worst


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="upstream inference.onnx (en_PP-OCRv4_mobile_rec)")
    p.add_argument("--output", required=True, help="surgered graph to write, e.g. rec_10x.onnx")
    p.add_argument("--height", type=int, default=REC_H)
    p.add_argument("--width", type=int, default=REC_W)
    p.add_argument("--validate", type=int, default=50, help="inputs to compare base vs surgered (0 = skip)")
    p.add_argument("--validate-images", help="optional folder of text/plate crops for --validate "
                   "(default: random images)")
    args = p.parse_args()
    assert args.height == 48 and args.width % 8 == 0, "PP-OCRv4 rec needs H=48 and W divisible by 8"

    model = onnx.load(args.input)
    in_name = model.graph.input[0].name
    before = collections.Counter(n.op_type for n in model.graph.node)

    model, ok = simplify(model, overwrite_input_shapes={in_name: [1, 3, args.height, args.width]})
    assert ok, "onnxsim could not validate the static model"
    gr = G(model)
    print(f"[1] static {args.height}x{args.width} + onnxsim: {sum(before.values())} -> {len(gr.g.node)} nodes")
    print(f"[2] input contract (RGB 0..1, normalization folded): {pass_input_contract(gr, in_name)}")
    print(f"[3a] affine folded into producer Conv: {pass_fold_affine_into_producer_conv(gr)}")
    print(f"[4] HardSigmoid*x -> HardSwish: {pass_hardsigmoid_mul(gr)}")
    print(f"[3b] affine folded into consumer Conv: {pass_fold_affine_into_consumer_convs(gr)}")
    print(f"[5] GlobalAveragePool -> ReduceMean: {pass_gap_to_reducemean(gr)}")
    print(f"[6] Unsqueeze/Squeeze pairs removed: {pass_unsqueeze_squeeze(gr)}")
    print(f"[7] SVTR neck rebuilt in 4D: {pass_neck_4d(gr)} blocks")
    print(f"[8] CTC head -> 1x1 Conv, [1,1,T,C] logits: {pass_head_4d(gr)}")
    rename_io(gr, in_name, "image", "logits")
    drop_unused_initializers(gr)

    for o in gr.m.opset_import:  # HardSwish needs opset 14; the other ops are unchanged 11 -> 14.
        if o.domain in ("", "ai.onnx"):
            o.version = max(o.version, 14)
    del gr.g.value_info[:]
    model = onnx.shape_inference.infer_shapes(gr.m)
    model, ok = simplify(model)
    assert ok, "onnxsim could not validate the rewritten model"
    onnx.checker.check_model(model)
    onnx.save(model, args.output)

    after = collections.Counter(n.op_type for n in model.graph.node)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(model.graph.value_info) + list(model.graph.output)}
    not4d = sorted({len(s) for s in shapes.values() if len(s) != 4})
    out = model.graph.output[0]
    print(f"nodes: {sum(before.values())} -> {sum(after.values())}   non-4D tensor ranks: {not4d or 'none'}")
    print("ops after:", dict(sorted(after.items(), key=lambda kv: -kv[1])))
    print(f"output {out.name}: {[d.dim_value for d in out.type.tensor_type.shape.dim]}")
    print(f"Saved MLA-ready graph: {args.output}")

    if args.validate:
        inputs = validation_inputs(args.validate_images, args.validate, args.height, args.width)
        if validate(args.input, args.output, inputs) > 1e-3:
            raise SystemExit("validation failed: surgered graph differs from the original")


if __name__ == "__main__":
    main()
