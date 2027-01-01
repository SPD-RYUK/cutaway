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
import numbers
from collections.abc import Iterable, Iterator
from typing import Any

import torch
from torch import nn
from torch.nn.parameter import UninitializedBuffer, UninitializedParameter
from torch.overrides import TorchFunctionMode

from cutaway import axes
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
        "norm": "_NormBase LayerNorm LayerNorm2d GroupNorm RMSNorm LocalResponseNorm "
        "FrozenBatchNorm2d",
        "act": "ReLU ReLU6 LeakyReLU PReLU RReLU ELU SELU CELU GELU SiLU Swish Mish Sigmoid "
        "Hardsigmoid Tanh Hardtanh Hardswish Softmax Softmax2d LogSoftmax Softplus "
        "Softsign LogSigmoid GLU",
        "pool": "_MaxPoolNd _AvgPoolNd _AdaptiveMaxPoolNd _AdaptiveAvgPoolNd _LPPoolNd "
        "FractionalMaxPool2d FractionalMaxPool3d SelectAdaptivePool2d",
        "linear": "Linear",
        "dropout": "_DropoutNd StochasticDepth DropPath",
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
    "narrow select __getitem__ chunk split split_with_sizes unbind pad to type_as "
    "float half double detach clone cpu cuda mT mH T H data real imag".split()
)

# With only one tensor operand (x * 0.5, x - mean) these just rescale the values.
_ARITHMETIC = frozenset(
    "add add_ sub sub_ rsub mul mul_ div div_ true_divide pow neg __add__ __radd__ __iadd__ "
    "__sub__ __rsub__ __mul__ __rmul__ __truediv__ __rtruediv__ __pow__ __neg__".split()
)


def _module_kind(module: nn.Module) -> Kind | None:
    for cls in type(module).__mro__:
        # Only known library classes: models often call a block of theirs "Upsample" or "Linear".
        if cls.__name__ in _MODULE_KINDS and cls.__module__.split(".")[0] in (
            "torch",
            "torchvision",
            "timm",
            "segmentation_models_pytorch",
        ):
            return _MODULE_KINDS[cls.__name__]
    return None


def _is_layer(module: nn.Module) -> bool:
    """A layer is drawn as one thing: whatever it does inside is not recorded."""
    kind = _module_kind(module)
    # Fused norm+act containers (e.g. timm's BatchNormAct2d) carry an activation child.
    if kind == "norm" and any(not isinstance(child, nn.Identity) for child in module.children()):
        return False
    return kind is not None or not any(module.children())


def _normalize_stride(value: Any, dims: int) -> tuple[int, ...]:
    if value is None:
        return (1,) * dims
    if isinstance(value, numbers.Integral):
        return (int(value),) * dims
    if isinstance(value, tuple | list):
        return tuple(int(v) for v in value)
    return (1,) * dims


def _call_stride(args: tuple, kwargs: dict, dims: int) -> tuple[int, ...]:
    raw = kwargs["stride"] if "stride" in kwargs else (args[3] if len(args) > 3 else None)
    return _normalize_stride(raw, dims)


def _weight(args: tuple, kwargs: dict) -> torch.Tensor:
    """The filter weights in a call to conv2d and friends."""
    return args[1] if len(args) > 1 else kwargs["weight"]


def _module_config(module: nn.Module) -> str:
    return repr([getattr(module, a, None) for a in ("stride", "padding", "dilation", "groups")])


def _call_config(args: tuple, kwargs: dict) -> str:
    named = sorted((k, v) for k, v in kwargs.items() if k not in ("input", "weight", "bias"))
    return repr((args[3:], named))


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
        self.axes: dict[int, axes.Axes] = {}  # id(tensor) -> what its dimensions hold
        self.failed: tuple[str, list[tuple[int, ...]]] | None = None  # the operation that raised
        self.computed = False  # has the running layer made new values, or only rearranged?
        # The modules running now, outermost first: (path, module, shapes it was given).
        self.stack: list[tuple[str, nn.Module, list[tuple[int, ...]]]] = []
        self.inside_layer = 0
        self.handles = []
        self.paths: dict[nn.Module, list[str]] = {}
        for path, module in model.named_modules(remove_duplicate=False):
            self.paths.setdefault(module, []).append(path)
        given = axes.usual(blank.dim())
        self.nodes.append(
            Node(0, "input", "input", "input", tuple(blank.shape), (), "", axes=given)
        )
        self._remember(blank, 0)
        self.axes[id(blank)] = given

    def attach(self) -> None:
        for module in self.paths:
            self.handles.append(module.register_forward_pre_hook(self._enter, with_kwargs=True))
            self.handles.append(module.register_forward_hook(self._leave, with_kwargs=True))

    def detach(self) -> None:
        for handle in self.handles:
            handle.remove()

    def location(self) -> str:
        """Where the forward pass was and what it had been given, for error messages."""
        where, shapes = "the model", []
        if self.stack:
            path, module, shapes = self.stack[-1]
            kind = type(module).__name__
            where = f"'{path}' ({kind})" if path else kind
        if self.failed:
            name, given = self.failed
            return f"{name}() inside {where}, given shapes {', '.join(map(str, given))}"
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
            if not self.inside_layer:
                self.computed = False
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
        kind = _module_kind(module) or "other"
        if kind == "other" and not self.computed and not list(module.parameters(recurse=False)):
            # It only rearranged its input (Permute, ZeroPad2d...), so it is not a block.
            self._carry(_tensors((args, kwargs)), _tensors(output))
            return
        convolves = kind in ("conv", "deconv")
        kernel = tuple(getattr(module, "kernel_size", ())) if convolves else ()
        stride = (
            _normalize_stride(getattr(module, "stride", None), len(kernel)) if convolves else ()
        )
        self._record(
            kind,
            path or type_name,
            type_name,
            _tensors((args, kwargs)),
            _tensors(output),
            path.rpartition(".")[0],
            kernel,
            _module_config(module) if convolves else "",
            stride,
        )

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", "?")
        if name == "__get__":  # reading a property: .mT transposes, .shape is of no interest
            name = getattr(getattr(func, "__self__", None), "__name__", name)
            if name not in _PASS_THROUGH:
                return func(*args, **kwargs)
        self.failed = None
        try:
            result = func(*args, **kwargs)
        except Exception:
            if not self.inside_layer:
                self.failed = (name, [tuple(t.shape) for t in _tensors((args, kwargs))])
            raise
        # Checked even inside layers: nn.Conv2d ends up calling conv2d here too.
        if name in _CONVOLUTIONS:
            self._require_batch(args, kwargs)
        if name == "__setitem__" and not self.inside_layer:
            self._write(*args)
        outputs = list(_tensors(result))
        if outputs:
            self._follow_axes(name, args, kwargs, outputs)
            if not self.inside_layer:
                self._function(name, args, kwargs, outputs)
            elif name not in _PASS_THROUGH:
                self.computed = True
        return result

    def _follow_axes(
        self, name: str, args: tuple, kwargs: dict, outputs: list[torch.Tensor]
    ) -> None:
        tracked = [t for t in _tensors((args, kwargs)) if id(t) in self.axes]
        if not tracked:
            return
        for output in outputs:
            source = tracked[0]
            if output.dim() > source.dim() and not name.endswith("_as"):  # broadcasting
                source = next((t for t in tracked if t.dim() == output.dim()), source)
            other = self.axes.get(id(args[1])) if name in axes.PRODUCTS and len(args) > 1 else None
            self.axes[id(output)] = axes.follow(
                name,
                args,
                kwargs,
                tuple(source.shape),
                self.axes[id(source)],
                tuple(output.shape),
                other,
            )
            self.alive.append(output)

    def _write(self, target: torch.Tensor, index: Any, value: Any) -> None:
        """``target[index] = value``: the target now also holds what made the value."""
        if not isinstance(value, torch.Tensor) or id(value) not in self.producer:
            return
        if id(target) not in self.producer:  # a blank being filled in, such as zeros
            self.axes[id(target)] = axes.usual(target.dim())
            self._carry((value,), (target,))
        elif self.producer[id(target)] != self.producer[id(value)]:
            self._record(
                "concat", "slice", "slice", (target, value), (target,), self._scope(), (), ""
            )

    def _require_batch(self, args: tuple, kwargs: dict) -> None:
        """A convolution also accepts one image with no batch dimension, without complaint.

        It would then read our batch as the channels and every later shape would be wrong.
        That happens when input_size is missing a dimension.
        """
        data = args[0] if args else kwargs["input"]
        if data.dim() == _weight(args, kwargs).dim() - 1:
            raise TraceError(
                "a convolution read its input as one image with no batch dimension, "
                f"in {self.location()}\n"
                "Is input_size missing the channels? For images it is (channels, height, width)."
            )

    def _function(self, name: str, args: tuple, kwargs: dict, outputs: list[torch.Tensor]) -> None:
        # zeros_like(x) or x.new_ones(...) only borrow a shape; their values are not from x.
        if name.endswith("_like") or name.startswith("new_"):
            return
        operands = [t for t in _tensors((args, kwargs)) if id(t) in self.producer]
        if not operands:
            return
        if name in _PASS_THROUGH or (name in _ARITHMETIC and len(operands) == 1):
            self._carry(operands, outputs)
            return
        kind = _FUNCTION_KINDS.get(name, "other")
        convolves = name in _CONVOLUTIONS
        kernel = tuple(_weight(args, kwargs).shape[2:]) if convolves else ()
        config = _call_config(args, kwargs) if convolves else ""
        stride = _call_stride(args, kwargs, len(kernel)) if convolves else ()
        self._record(kind, name, name, operands, outputs, self._scope(), kernel, config, stride)

    def _record(
        self,
        kind: Kind,
        name: str,
        type_name: str,
        inputs: Iterable[torch.Tensor],
        outputs: Iterable[torch.Tensor],
        scope: str,
        kernel: tuple[int, ...],
        config: str,
        stride: tuple[int, ...] = (),
    ) -> None:
        given = list(inputs)
        sources = self.sources(given)
        results = list(outputs)
        if not sources or not results:
            return
        first = results[0]
        node = Node(
            len(self.nodes),
            kind,
            name,
            type_name,
            tuple(first.shape),
            sources,
            scope,
            kernel,
            config,
            self.axes.get(id(first)) or axes.usual(first.dim()),
            stride,
        )
        self.nodes.append(node)
        for tensor in results:
            self._remember(tensor, node.id)
            # Changed in place through a view, as in x[:, :4].add_(y): x has changed too.
            if any(tensor is t for t in given):
                base = tensor._base
                if base is not None and id(base) in self.producer:
                    self._remember(base, node.id)

    def sources(self, tensors: Iterable[torch.Tensor]) -> tuple[int, ...]:
        """Ids of the nodes that made these tensors, without repeats."""
        return tuple(dict.fromkeys(self.producer[id(t)] for t in tensors if id(t) in self.producer))

    def _carry(self, inputs: Iterable[torch.Tensor], outputs: Iterable[torch.Tensor]) -> None:
        """The outputs hold the same values as the first input, so they have the same maker."""
        sources = self.sources(inputs)
        if sources:
            for tensor in outputs:
                self._remember(tensor, sources[0])

    def _remember(self, tensor: torch.Tensor, node_id: int) -> None:
        self.producer[id(tensor)] = node_id
        self.alive.append(tensor)


def _blank_input(model: nn.Module, input_size: tuple[int, ...] | torch.Tensor) -> torch.Tensor:
    """A batch of one, all zeros, or the caller's tensor on the model's device and precision."""
    weight = next(itertools.chain(model.parameters(), model.buffers()), None)
    if isinstance(input_size, torch.Tensor):
        tensor = input_size.detach()
        if weight is None:
            return tensor
        dtype = (
            weight.dtype if weight.dtype.is_floating_point and tensor.is_floating_point() else None
        )
        return tensor.to(device=weight.device, dtype=dtype)
    if weight is None:
        return torch.zeros(1, *input_size)
    dtype = weight.dtype if weight.dtype.is_floating_point else None
    return torch.zeros(1, *input_size, device=weight.device, dtype=dtype)


def _require_shape(input_size: object) -> None:
    if isinstance(input_size, torch.Tensor):
        if input_size.ndim < 1 or not all(n > 0 for n in input_size.shape):
            raise TraceError(
                "input_size tensor should have at least 1 dimension and all positive sizes. "
                f"Got shape {tuple(input_size.shape)!r}."
            )
        return
    if not (
        isinstance(input_size, tuple | list)
        and input_size
        and all(isinstance(n, numbers.Integral) and n > 0 for n in input_size)
    ):
        raise TraceError(
            "input_size should be the shape of one input without the batch size, such as "
            f"(3, 224, 224) for a colour image. Got {input_size!r}."
        )


def _leading_batch_hint(input_size: tuple[int, ...] | torch.Tensor) -> str:
    if isinstance(input_size, tuple | list) and len(input_size) == 4 and input_size[0] == 1:
        return (
            f"Did you include the batch size? Pass {tuple(input_size[1:])} "
            "without a leading 1, or pass a batched torch.Tensor directly."
        )
    return ""


def _restore(buffers: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    """Put back any buffer the forward pass wrote to: batch_norm(training=True) ignores eval."""
    with torch.no_grad():
        for buffer, before in buffers:
            if buffer.shape == before.shape and not torch.equal(buffer, before):
                buffer.copy_(before)


def trace(model: nn.Module, input_size: tuple[int, ...] | torch.Tensor) -> Graph:
    """Run one blank input of shape ``(1, *input_size)`` (or a batched tensor) through the model.

    The model is left as it was. It runs in eval mode without gradients, then every
    module gets its own training flag back.

    Raises:
        TraceError: the forward pass failed, or the output can't be followed to the input.
    """
    _require_shape(input_size)
    model = getattr(model, "_orig_mod", model)  # a torch.compile wrapper: draw what it wraps
    weights = itertools.chain(model.parameters(), model.buffers())
    if any(isinstance(w, UninitializedParameter | UninitializedBuffer) for w in weights):
        model = copy.deepcopy(model)  # lazy layers create weights on first use: use a copy
    blank = _blank_input(model, input_size)
    recorder = _Recorder(model, blank)
    modes = {module: module.training for module in model.modules()}
    buffers = [
        (b, b.detach().clone())
        for b in model.buffers()
        if not isinstance(b, UninitializedBuffer) and not b.is_meta
    ]
    try:
        recorder.attach()
        # Set the flag directly, so a model's own train() override never runs.
        for module in modes:
            module.training = False
        try:
            with torch.no_grad(), recorder:
                result = model(blank)
        except TraceError as error:
            hint = _leading_batch_hint(input_size)
            if hint and "Did you include the batch size?" not in str(error):
                raise TraceError(f"{error}\n{hint}") from error
            raise
        except Exception as error:
            hint = _leading_batch_hint(input_size)
            if hint:
                detail = hint
            elif isinstance(input_size, torch.Tensor):
                detail = (
                    f"Check that input tensor of shape {tuple(input_size.shape)} fits your model."
                )
            else:
                detail = (
                    f"Check that input_size={input_size} fits your model (without the batch size)."
                )
            raise TraceError(
                f"the forward pass failed in {recorder.location()}\n{detail}\nPyTorch said: {error}"
            ) from error
    finally:
        recorder.detach()
        for module, training in modes.items():
            module.training = training
        _restore(buffers)
    outputs = recorder.sources(_tensors(result))
    if not outputs:
        raise TraceError(
            "couldn't follow the input to the model's output "
            "(cutaway looks for it in tensors, tuples, lists and dicts)"
        )
    return Graph(tuple(recorder.nodes), outputs)
