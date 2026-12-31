"""Record one forward pass of a model as a :class:`~cutaway.graph.Graph`.

Two listeners work together while the model runs:

- *Module hooks* see every layer object (``nn.Conv2d``, ``nn.ReLU``...) get called.
- A *torch function mode* sees every tensor operation, which catches the ones that
  are not layers, such as ``out += identity`` or ``torch.cat``.

Each output tensor is remembered together with the node that produced it, so when a
later step uses that tensor we know where the connection comes from.

This is the only module in cutaway that imports torch.
"""

import copy
import itertools
from collections.abc import Iterable, Iterator
from typing import Any

import torch
from torch import nn
from torch.nn.parameter import UninitializedBuffer, UninitializedParameter
from torch.overrides import TorchFunctionMode

from cutaway.graph import Graph, Kind, Node


class TraceError(ValueError):
    """The model couldn't be traced, so there is nothing to draw."""


def _table(groups: dict[Kind, str]) -> dict[str, Kind]:
    return {name: kind for kind, names in groups.items() for name in names.split()}


# Looked up along each module's inheritance chain, so a subclass of nn.Conv2d
# still counts as a convolution.
_MODULE_KINDS = _table(
    {
        "conv": "Conv1d Conv2d Conv3d",
        "deconv": "ConvTranspose1d ConvTranspose2d ConvTranspose3d",
        "norm": "_NormBase LayerNorm GroupNorm LocalResponseNorm FrozenBatchNorm2d",
        "act": "ReLU ReLU6 LeakyReLU PReLU RReLU ELU SELU CELU GELU SiLU Mish Sigmoid "
        "Hardsigmoid Tanh Hardtanh Hardswish Softmax Softmax2d LogSoftmax Softplus "
        "Softsign LogSigmoid GLU",
        "pool": "_MaxPoolNd _AvgPoolNd _AdaptiveMaxPoolNd _AdaptiveAvgPoolNd _LPPoolNd "
        "FractionalMaxPool2d FractionalMaxPool3d",
        "linear": "Linear",
        "dropout": "_DropoutNd StochasticDepth",
        "upsample": "Upsample _MaxUnpoolNd",
        "reshape": "Flatten Unflatten",
    }
)

_FUNCTION_KINDS = _table(
    {
        "conv": "conv1d conv2d conv3d",
        "deconv": "conv_transpose1d conv_transpose2d conv_transpose3d",
        "norm": "batch_norm layer_norm group_norm instance_norm local_response_norm normalize",
        "act": "relu relu_ relu6 leaky_relu leaky_relu_ prelu rrelu elu elu_ selu celu gelu "
        "silu mish sigmoid hardsigmoid tanh hardtanh hardswish softmax log_softmax "
        "softplus softsign logsigmoid glu",
        "pool": "max_pool1d max_pool2d max_pool3d max_pool1d_with_indices "
        "max_pool2d_with_indices max_pool3d_with_indices avg_pool1d avg_pool2d avg_pool3d "
        "adaptive_avg_pool1d adaptive_avg_pool2d adaptive_avg_pool3d adaptive_max_pool1d "
        "adaptive_max_pool2d adaptive_max_pool3d mean",
        "linear": "linear",
        "dropout": "dropout dropout1d dropout2d dropout3d alpha_dropout feature_alpha_dropout",
        "upsample": "interpolate upsample upsample_bilinear upsample_nearest",
        "reshape": "flatten",
        "add": "add add_ __add__ __radd__ __iadd__",
        "concat": "cat concat concatenate",
        "multiply": "mul mul_ __mul__ __rmul__ __imul__",
    }
)

_CONVOLUTIONS = frozenset(n for n, kind in _FUNCTION_KINDS.items() if kind in ("conv", "deconv"))

# These rearrange or convert numbers without computing new features, so their
# result still counts as coming from whatever produced their input.
_PASS_THROUGH = frozenset(
    "view view_as reshape reshape_as permute contiguous transpose t movedim moveaxis "
    "swapaxes swapdims unsqueeze squeeze expand expand_as broadcast_to unflatten ravel "
    "narrow select __getitem__ __get__ chunk split split_with_sizes unbind pad to type_as "
    "float half double detach clone cpu cuda".split()
)

# With only one tensor operand (x * 0.5, x - mean) these just rescale the values.
_ARITHMETIC = frozenset(
    "add add_ sub sub_ rsub mul mul_ div div_ true_divide pow neg __add__ __radd__ __iadd__ "
    "__sub__ __rsub__ __mul__ __rmul__ __truediv__ __rtruediv__ __pow__ __neg__".split()
)


def _module_kind(module: nn.Module) -> Kind | None:
    for cls in type(module).__mro__:
        if cls.__name__ in _MODULE_KINDS:
            return _MODULE_KINDS[cls.__name__]
    return None


def _is_layer(module: nn.Module) -> bool:
    """A layer is drawn as one thing: whatever it does inside is not recorded."""
    return _module_kind(module) is not None or not any(module.children())


def _tensors(value: Any) -> Iterator[torch.Tensor]:
    """Every tensor inside a value, however it is nested in tuples, lists and dicts."""
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensors(item)


class _Recorder(TorchFunctionMode):
    """Builds the node list while the model runs."""

    def __init__(self, model: nn.Module, blank: torch.Tensor) -> None:
        super().__init__()
        self.nodes: list[Node] = []
        self.producer: dict[int, int] = {}  # id(tensor) -> id of the node that made it
        self.alive: list[torch.Tensor] = []  # stops Python from reusing those ids
        # The modules running now, outermost first: (path, module, shapes it was given).
        self.stack: list[tuple[str, nn.Module, list[tuple[int, ...]]]] = []
        self.inside_layer = 0
        self.handles = []
        self.paths: dict[nn.Module, list[str]] = {}
        for path, module in model.named_modules(remove_duplicate=False):
            self.paths.setdefault(module, []).append(path)
        self.nodes.append(Node(0, "input", "input", "input", tuple(blank.shape), (), ""))
        self._remember(blank, 0)

    def attach(self) -> None:
        for module in self.paths:
            self.handles.append(module.register_forward_pre_hook(self._enter, with_kwargs=True))
            self.handles.append(module.register_forward_hook(self._leave, with_kwargs=True))

    def detach(self) -> None:
        for handle in self.handles:
            handle.remove()

    def location(self) -> str:
        """Which module was running and what it was given, for error messages."""
        if not self.stack:
            return "the model"
        path, module, shapes = self.stack[-1]
        kind = type(module).__name__
        where = f"'{path}' ({kind})" if path else kind
        given = ", ".join(map(str, shapes))
        return f"{where}, which got input of shape {given}" if given else where

    def _scope(self) -> str:
        return self.stack[-1][0] if self.stack else ""

    def _enter(self, module: nn.Module, args: tuple, kwargs: dict) -> None:
        # A shared module has several paths; take the one under whoever is calling it.
        parent = self._scope()
        paths = self.paths[module]
        path = next((p for p in paths if p.startswith(f"{parent}.")), paths[0])
        shapes = [tuple(t.shape) for t in _tensors((args, kwargs))]
        self.stack.append((path, module, shapes))
        if _is_layer(module):
            self.inside_layer += 1

    def _leave(self, module: nn.Module, args: tuple, kwargs: dict, output: Any) -> None:
        path = self.stack.pop()[0]
        if not _is_layer(module):
            return
        self.inside_layer -= 1
        # Identity and an empty Sequential hand their input straight back.
        if self.inside_layer or isinstance(module, nn.Identity | nn.Sequential):
            return
        type_name = type(module).__name__
        self._record(
            _module_kind(module) or "other",
            path or type_name,
            type_name,
            _tensors((args, kwargs)),
            _tensors(output),
            path.rpartition(".")[0],
        )

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", "?")
        result = func(*args, **kwargs)
        # Checked even inside layers: nn.Conv2d ends up calling conv2d here too.
        if name in _CONVOLUTIONS:
            self._require_batch(args, kwargs)
        if not self.inside_layer:
            self._function(name, (args, kwargs), result)
        return result

    def _require_batch(self, args: tuple, kwargs: dict) -> None:
        """A convolution also accepts one image with no batch dimension, without complaint.

        It would then read our batch as the channels and every later shape would be wrong.
        That happens when input_size is missing a dimension.
        """
        data = args[0] if args else kwargs["input"]
        weight = args[1] if len(args) > 1 else kwargs["weight"]
        if data.dim() == weight.dim() - 1:
            raise TraceError(
                "a convolution read its input as one image with no batch dimension, "
                f"in {self.location()}\n"
                "Is input_size missing the channels? For images it is (channels, height, width)."
            )

    def _function(self, name: str, arguments: Any, result: Any) -> None:
        outputs = list(_tensors(result))
        # zeros_like(x) or x.new_ones(...) only borrow a shape; their values are not from x.
        if not outputs or name.endswith("_like") or name.startswith("new_"):
            return
        operands = [t for t in _tensors(arguments) if id(t) in self.producer]
        if not operands:
            return
        if name in _PASS_THROUGH or (name in _ARITHMETIC and len(operands) == 1):
            source = self.producer[id(operands[0])]
            for tensor in outputs:
                self._remember(tensor, source)
            return
        kind = _FUNCTION_KINDS.get(name, "other")
        self._record(kind, name, name, operands, outputs, self._scope())

    def _record(
        self,
        kind: Kind,
        name: str,
        type_name: str,
        inputs: Iterable[torch.Tensor],
        outputs: Iterable[torch.Tensor],
        scope: str,
    ) -> None:
        sources = self.sources(inputs)
        results = list(outputs)
        if not sources or not results:
            return
        node = Node(len(self.nodes), kind, name, type_name, tuple(results[0].shape), sources, scope)
        self.nodes.append(node)
        for tensor in results:
            self._remember(tensor, node.id)

    def sources(self, tensors: Iterable[torch.Tensor]) -> tuple[int, ...]:
        """Ids of the nodes that made these tensors, without repeats."""
        return tuple(dict.fromkeys(self.producer[id(t)] for t in tensors if id(t) in self.producer))

    def _remember(self, tensor: torch.Tensor, node_id: int) -> None:
        self.producer[id(tensor)] = node_id
        self.alive.append(tensor)


def _blank_input(model: nn.Module, input_size: tuple[int, ...]) -> torch.Tensor:
    """A batch of one, all zeros, on the model's device and in its precision."""
    weight = next(itertools.chain(model.parameters(), model.buffers()), None)
    if weight is None:
        return torch.zeros(1, *input_size)
    dtype = weight.dtype if weight.dtype.is_floating_point else None
    return torch.zeros(1, *input_size, device=weight.device, dtype=dtype)


def trace(model: nn.Module, input_size: tuple[int, ...]) -> Graph:
    """Run one blank input of shape ``(1, *input_size)`` through the model and record it.

    The model is left as it was. It runs in eval mode without gradients, then every
    module gets its own training flag back.

    Raises:
        TraceError: the forward pass failed, or the output can't be followed to the input.
    """
    weights = itertools.chain(model.parameters(), model.buffers())
    if any(isinstance(w, UninitializedParameter | UninitializedBuffer) for w in weights):
        model = copy.deepcopy(model)  # lazy layers create weights on first use: use a copy
    blank = _blank_input(model, input_size)
    recorder = _Recorder(model, blank)
    modes = {module: module.training for module in model.modules()}
    try:
        recorder.attach()
        # Set the flag directly, so a model's own train() override never runs.
        for module in modes:
            module.training = False
        try:
            with torch.no_grad(), recorder:
                result = model(blank)
        except TraceError:
            raise
        except Exception as error:
            raise TraceError(
                f"the forward pass failed in {recorder.location()}\n"
                f"Check that input_size={input_size} fits your model (without the batch size).\n"
                f"PyTorch said: {error}"
            ) from error
    finally:
        recorder.detach()
        for module, training in modes.items():
            module.training = training
    outputs = recorder.sources(_tensors(result))
    if not outputs:
        raise TraceError(
            "couldn't follow the input to the model's output "
            "(cutaway looks for it in tensors, tuples, lists and dicts)"
        )
    return Graph(tuple(recorder.nodes), outputs)
