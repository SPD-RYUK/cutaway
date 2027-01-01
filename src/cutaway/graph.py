"""The record of one forward pass: every step, its output shape, and what fed it."""

from dataclasses import dataclass
from typing import Literal

Kind = Literal[
    "input",
    "conv",
    "deconv",
    "norm",
    "act",
    "pool",
    "linear",
    "dropout",
    "upsample",
    "reshape",
    "add",
    "concat",
    "multiply",
    "other",
]


@dataclass(frozen=True)
class Node:
    """One step of the forward pass: a layer call or a tensor operation."""

    id: int
    kind: Kind
    name: str  # module path ("layer1.0.conv1") or function name ("add_")
    type_name: str  # "Conv2d", "add_"
    shape: tuple[int, ...]  # output shape including the batch dimension
    inputs: tuple[int, ...]  # ids of the nodes that fed this one
    scope: str  # enclosing module path, "" at top level
    kernel: tuple[int, ...] = ()  # filter size of a convolution, e.g. (3, 3)
    config: str = ""  # a convolution's stride, padding, dilation and groups
    axes: tuple[str, ...] = ()  # what each entry of shape holds, see cutaway.axes
    stride: tuple[int, ...] = ()  # step size of a convolution, e.g. (2, 2)


@dataclass(frozen=True)
class Graph:
    """All the steps in the order they ran. ``nodes[0]`` is the input."""

    nodes: tuple[Node, ...]
    outputs: tuple[int, ...]
