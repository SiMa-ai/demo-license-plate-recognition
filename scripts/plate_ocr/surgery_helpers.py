"""ONNX graph helpers for graph_surgery_rec.py.

Copied unchanged from the PP-OCRv4 DBNet surgery (graph_surgery_dbnet.py): the mutable graph view
G, attribute lookup, the PP-LCNetV3 scalar-affine folds, GlobalAveragePool -> ReduceMean, I/O
renaming and initializer cleanup. Every pass is exact (no change to the math).
"""
from __future__ import annotations

import collections

import numpy as np
import onnx
from onnx import helper, numpy_helper

class G:
    """Small mutable view over an ONNX graph."""

    def __init__(self, model: onnx.ModelProto):
        self.m = model
        self.g = model.graph
        self.refresh()

    def refresh(self):
        self.init = {i.name: i for i in self.g.initializer}
        self.prod = {o: n for n in self.g.node for o in n.output}
        self.cons = collections.defaultdict(list)
        for n in self.g.node:
            for i in n.input:
                self.cons[i].append(n)
        self.graph_outputs = {o.name for o in self.g.output}

    def arr(self, name):
        return numpy_helper.to_array(self.init[name]) if name in self.init else None

    def set_arr(self, name, value):
        new = numpy_helper.from_array(np.asarray(value, dtype=np.float32), name)
        if name in self.init:
            self.init[name].CopyFrom(new)
        else:
            self.g.initializer.append(new)
            self.init[name] = self.g.initializer[-1]

    def const_input(self, node):
        """(const_name, other_input) for a binary op with exactly one initializer input."""
        a, b = node.input
        if a in self.init and b not in self.init:
            return a, b
        if b in self.init and a not in self.init:
            return b, a
        return None, None

    def single_consumer(self, tensor):
        c = self.cons.get(tensor, [])
        return c[0] if len(c) == 1 and tensor not in self.graph_outputs else None

    def bypass(self, node, replacement):
        """Remove `node`, rewiring consumers of its output to `replacement`."""
        out = node.output[0]
        for c in self.cons.get(out, []):
            for k, name in enumerate(c.input):
                if name == out:
                    c.input[k] = replacement
        for o in self.g.output:
            if o.name == out:
                o.name = replacement
        self.g.node.remove(node)
        self.refresh()

    def ensure_bias(self, conv, out_channels):
        if len(conv.input) < 3 or not conv.input[2]:
            name = conv.name + "_bias"
            self.set_arr(name, np.zeros(out_channels, np.float32))
            if len(conv.input) < 3:
                conv.input.append(name)
            else:
                conv.input[2] = name
        return conv.input[2]


def attr(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default



# ---------------------------------------------------------------- passes
def _scalar_affine_after(gr: G, tensor):
    """Return (mul, add, s, b) if `tensor` feeds only Mul(scalar) -> Add(scalar)."""
    mul = gr.single_consumer(tensor)
    if mul is None or mul.op_type != "Mul":
        return None
    sname, _ = gr.const_input(mul)
    if sname is None or gr.arr(sname).size != 1:
        return None
    add = gr.single_consumer(mul.output[0])
    if add is None or add.op_type != "Add":
        return None
    bname, _ = gr.const_input(add)
    if bname is None or gr.arr(bname).size != 1:
        return None
    return mul, add, float(gr.arr(sname).reshape(-1)[0]), float(gr.arr(bname).reshape(-1)[0])


def pass_fold_affine_into_producer_conv(gr: G) -> int:
    folded = 0
    for conv in [n for n in gr.g.node if n.op_type == "Conv"]:
        hit = _scalar_affine_after(gr, conv.output[0])
        if hit is None:
            continue
        mul, add, s, b = hit
        w = gr.arr(conv.input[1])
        bname = gr.ensure_bias(conv, w.shape[0])
        gr.set_arr(conv.input[1], w * s)
        gr.set_arr(bname, gr.arr(bname) * s + b)
        gr.bypass(mul, conv.output[0])
        gr.bypass(add, conv.output[0])
        folded += 1
    return folded


def pass_fold_affine_into_consumer_convs(gr: G) -> int:
    """y = s*x + b feeding only unpadded Convs: W' = s*W, bias' = bias + b*sum(W)."""
    folded = 0
    for mul in [n for n in gr.g.node if n.op_type == "Mul"]:
        if mul not in gr.g.node:
            continue
        sname, x = gr.const_input(mul)
        if sname is None or gr.arr(sname).size != 1:
            continue
        add = gr.single_consumer(mul.output[0])
        if add is None or add.op_type != "Add":
            continue
        bname, _ = gr.const_input(add)
        if bname is None or gr.arr(bname).size != 1:
            continue
        consumers = gr.cons.get(add.output[0], [])
        if add.output[0] in gr.graph_outputs or not consumers:
            continue
        ok = all(
            c.op_type == "Conv" and c.input[0] == add.output[0]
            and not any(attr(c, "pads", [0, 0, 0, 0]))
            and attr(c, "auto_pad", b"NOTSET") in (b"NOTSET", "NOTSET", b"VALID", "VALID")
            and len(gr.cons[c.input[1]]) == 1
            for c in consumers
        )
        if not ok:
            continue
        s = float(gr.arr(sname).reshape(-1)[0])
        b = float(gr.arr(bname).reshape(-1)[0])
        for c in consumers:
            w = gr.arr(c.input[1])
            bias_name = gr.ensure_bias(c, w.shape[0])
            gr.set_arr(bias_name, gr.arr(bias_name) + b * w.sum(axis=(1, 2, 3)))
            gr.set_arr(c.input[1], w * s)
        gr.bypass(add, mul.output[0])
        gr.bypass(mul, x)
        folded += 1
    return folded



def pass_gap_to_reducemean(gr: G) -> int:
    count = 0
    for i, n in enumerate(list(gr.g.node)):
        if n.op_type != "GlobalAveragePool":
            continue
        rm = helper.make_node("ReduceMean", [n.input[0]], [n.output[0]], name=n.name + "_reducemean",
                              axes=[2, 3], keepdims=1)
        idx = list(gr.g.node).index(n)
        gr.g.node.insert(idx, rm)
        gr.g.node.remove(n)
        count += 1
    gr.refresh()
    return count


def rename_io(gr: G, old_in, new_in, new_out):
    for n in gr.g.node:
        for k, name in enumerate(n.input):
            if name == old_in:
                n.input[k] = new_in
    gr.g.input[0].name = new_in
    old_out = gr.g.output[0].name
    for n in gr.g.node:
        for k, name in enumerate(n.output):
            if name == old_out:
                n.output[k] = new_out
    gr.g.output[0].name = new_out
    gr.refresh()


def drop_unused_initializers(gr: G):
    used = {i for n in gr.g.node for i in n.input}
    keep = [i for i in gr.g.initializer if i.name in used]
    del gr.g.initializer[:]
    gr.g.initializer.extend(keep)
    gr.refresh()

