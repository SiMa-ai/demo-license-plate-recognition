"""Cut the YOLO11s licence-plate ONNX at its raw Detect heads (model.23 cv2/cv3), before DFL, box decode and
sigmoid, so SiMa BoxDecode (YoloV8 decode type) can decode it. Same recipe as the registry yolo11s surgery."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx

from common import ANCHOR_COUNT, CLASS_COUNT, HEADS, INPUT, INPUT_SHAPE, OUTPUT_SHAPES

SOURCE_OUTPUT_SHAPES = {"output0": [1, 4 + CLASS_COUNT, ANCHOR_COUNT]}


def _require(condition, message):
    if not condition:
        raise ValueError(f"Unsupported YOLO11s plate graph: {message}")


def _shapes(values):
    return {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in values}


def _rename_value(model, old, new):
    for node in model.graph.node:
        for values in (node.input, node.output):
            for index, value in enumerate(values):
                if value == old:
                    values[index] = new


def _prune(model):
    needed = {v.name for v in model.graph.output}
    kept = []
    for node in reversed(model.graph.node):
        if any(name in needed for name in node.output):
            kept.append(node)
            needed.update(node.input)
    del model.graph.node[:]
    model.graph.node.extend(reversed(kept))
    inits = [v for v in model.graph.initializer if v.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(inits)


def prepare_model(source: Path, output: Path) -> Path:
    model = onnx.load(source)
    onnx.checker.check_model(model)
    _require(_shapes(model.graph.input) == {INPUT: INPUT_SHAPE}, f"inputs {_shapes(model.graph.input)}")
    _require(_shapes(model.graph.output) == SOURCE_OUTPUT_SHAPES, f"outputs {_shapes(model.graph.output)}")
    producers = {name: node for node in model.graph.node for name in node.output}
    for name, head in HEADS.items():
        _require(head in producers and producers[head].op_type == "Conv", f"no Conv produces {head}")
        _rename_value(model, head, name)
    del model.graph.output[:]
    model.graph.output.extend(
        onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, s) for n, s in OUTPUT_SHAPES.items()
    )
    _prune(model)
    unfolded = sorted({n.op_type for n in model.graph.node} & {"Constant", "Shape"})
    _require(not unfolded, f"heads still depend on {unfolded}; fold the source with onnxsim first")
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare_model(args.model, args.output))
