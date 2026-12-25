# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Helpers shared by several model test modules."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

if TYPE_CHECKING:
    from onnx import GraphProto, NodeProto

#: Spread of the random ``lora_B`` weights. DoRA normalises the adapted weight per output channel, so the adapters'
#: effect on PE-Core-T features saturates near this value instead of growing without bound.
LORA_B_STD = 0.5
#: ONNX operators that read elements of their first (data) input at given indices.
_GATHER_OPS = frozenset({"Gather", "GatherElements", "GatherND"})


def perturb_lora_b(module: nn.Module, std: float = LORA_B_STD) -> None:
    """Give every LoRA ``B`` matrix in *module* random nonzero weights.

    PEFT initialises ``lora_B`` to zero, so fresh adapters (and DoRA, whose magnitude starts at the weight norm) leave
    every projection unchanged. A test comparing against adapted output then passes whether or not the adapters run.

    Args:
        module: Model holding PEFT LoRA or DoRA layers.
        std: Standard deviation of the new weights.
    """
    lora_b = [param for name, param in module.named_parameters() if "lora_B" in name]
    assert lora_b, "the module holds no LoRA B weights"
    with torch.no_grad():
        for param in lora_b:
            param.normal_(0.0, std)


def torchscript_trace(
    module: nn.Module, example_inputs: torch.Tensor | tuple[torch.Tensor, ...], **kwargs: bool
) -> torch.jit.ScriptModule:
    """Trace *module* with the TorchScript tracer on any supported PyTorch.

    PyTorch 2.16 removed the public ``torch.jit.trace`` and keeps the tracer in ``torch.jit._trace``.

    Args:
        module: Module to trace.
        example_inputs: Input the trace runs on.
        **kwargs: Flags passed to the tracer, such as ``check_trace`` or ``strict``.

    Returns:
        The traced module.
    """
    trace = getattr(torch.jit, "trace", None) or torch.jit._trace.trace
    return trace(module, example_inputs, **kwargs)


def onnx_constants(graph: GraphProto) -> dict[str, np.ndarray]:
    """Values of an ONNX graph's initializers and ``Constant`` node outputs, by tensor name.

    Args:
        graph: Graph to read.

    Returns:
        Every tensor whose value is fixed in the graph file.
    """
    import onnx  # local: the package is optional
    from onnx import numpy_helper

    constants = {initializer.name: numpy_helper.to_array(initializer) for initializer in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            value = onnx.helper.get_attribute_value(node.attribute[0])
            constants[node.output[0]] = (
                numpy_helper.to_array(value) if isinstance(value, onnx.TensorProto) else np.asarray(value)
            )
    return constants


def strided_slices(nodes: Iterable[NodeProto], constants: dict[str, np.ndarray]) -> list[str]:
    """Names of the ``Slice`` nodes among *nodes* that step by anything but 1 on some axis.

    A ``Slice`` without a steps input steps by 1 on every axis.

    Args:
        nodes: Nodes to check; nodes of other types are ignored.
        constants: Constant tensors of their graph, as returned by :func:`onnx_constants`.

    Returns:
        The strided slices' node names, in graph order.

    Raises:
        AssertionError: If a ``Slice`` takes its steps from a tensor that is not a graph constant, so its stride cannot
            be checked.
    """
    strided = []
    for node in nodes:
        if node.op_type != "Slice" or len(node.input) < 5 or not node.input[4]:
            continue
        steps = constants.get(node.input[4])
        if steps is None:
            raise AssertionError(f"Slice {node.name!r} takes its steps from {node.input[4]!r}, not a graph constant.")
        if (steps != 1).any():
            strided.append(node.name)
    return strided


def constant_gathers(nodes: Iterable[NodeProto], constants: dict[str, np.ndarray]) -> list[str]:
    """Names of the gather nodes among *nodes* whose data input is a graph constant.

    Such a gather re-orders a weight or table on every run instead of once at export, for example a row gather of a
    projection weight that constant folding left in place. Shape-arithmetic gathers read a ``Shape`` output and are not
    reported.

    Args:
        nodes: Nodes to check; nodes of other types are ignored.
        constants: Constant tensors of their graph, as returned by :func:`onnx_constants`.

    Returns:
        The names of the ``Gather``, ``GatherElements`` and ``GatherND`` nodes that read a constant, in graph order.
    """
    return [node.name for node in nodes if node.op_type in _GATHER_OPS and node.input[0] in constants]
