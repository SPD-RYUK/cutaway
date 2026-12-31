"""Follow what each dimension of a tensor holds through the forward pass.

A shape alone doesn't say which number counts the channels. Models move them to the end
(ConvNeXt), drop the batch dimension (``squeeze()`` on a single image) or average the
channels away, so every tensor carries one of these for each of its dimensions:

- batch: which input
- channel: the features
- sub: a piece split off the channels, as in channel shuffle or attention heads
- space: position, such as height and width

These are plain functions on shapes. Nothing here needs torch.
"""

import math
from collections.abc import Sequence

BATCH, CHANNEL, SUB, SPACE = "batch", "channel", "sub", "space"

Axes = tuple[str, ...]

PRODUCTS = ("matmul", "__matmul__", "bmm", "mm")
# These can remove the dimensions named by their ``dim`` argument.
_REDUCTIONS = frozenset(
    "mean nanmean sum nansum prod max min amax amin argmax argmin std var median nanmedian "
    "mode logsumexp any all count_nonzero select unbind norm quantile linalg_vector_norm".split()
)
_DIM_COMES_SECOND = ("norm", "quantile", "linalg_vector_norm")  # after p, q or ord


def usual(ndim: int) -> Axes:
    """(batch, channels, space...), the arrangement PyTorch layers expect."""
    return (CHANNEL,) if ndim == 1 else ((BATCH, CHANNEL) + (SPACE,) * ndim)[:ndim]


def follow(
    name: str,
    args: tuple,
    kwargs: dict,
    shape: tuple[int, ...],
    axes: Axes,
    out_shape: tuple[int, ...],
    other: Axes | None = None,
) -> Axes:
    """The axes of an operation's output, given the shape and axes of its input.

    ``other`` are the axes of the second input of a matrix product.
    """
    ndim, out = len(shape), len(out_shape)
    if name.startswith("conv"):
        return usual(out)
    if (order := _order(name, args, kwargs, ndim)) is not None:
        return tuple(axes[i] for i in order)
    result: Axes | None = None
    if name == "__getitem__":
        result = _indexed(args[1], axes)
    elif name == "flatten":
        result = _flattened(args, kwargs, axes)
    elif name == "squeeze":
        dim = kwargs.get("dim", args[1] if len(args) > 1 else None)
        dims = range(ndim) if dim is None else [d % ndim for d in _listed(dim)]
        result = tuple(a for i, a in enumerate(axes) if not (i in dims and shape[i] == 1))
    elif name in ("unsqueeze", "stack"):
        dim = kwargs.get("dim", args[1] if len(args) > 1 else 0) % (ndim + 1)
        new = BATCH if dim == 0 and BATCH not in axes else SPACE
        result = (*axes[:dim], new, *axes[dim:])
    elif name in PRODUCTS and other and ndim > 1 and len(other) > 1:
        result = (*axes[:-1], other[-1])
    elif name in _REDUCTIONS and out < ndim:
        result = _reduced(name, args, kwargs, axes)
    elif name not in ("view", "view_as", "reshape", "reshape_as") and out == ndim:
        return axes
    if result is not None and len(result) == out:
        return result
    return _reshaped(shape, axes, out_shape)


def _listed(value) -> list[int]:
    return [value] if isinstance(value, int) else list(value)


def _order(name: str, args: tuple, kwargs: dict, ndim: int) -> list[int] | None:
    """For operations that only move dimensions: which input dimension lands where."""
    if name == "permute":
        given = kwargs.get("dims", args[1:])
        if len(given) == 1 and not isinstance(given[0], int):
            given = given[0]
        return [d % ndim for d in given]
    if name in ("T", "H"):
        return list(range(ndim))[::-1]
    if name == "t":
        return list(range(ndim))[::-1]
    if name in ("transpose", "swapaxes", "swapdims", "mT", "mH"):
        keys = ("dim0", "dim1", "axis0", "axis1")
        named = [kwargs[k] for k in keys if k in kwargs]
        first, second = (-1, -2) if name in ("mT", "mH") else (*args[1:], *named)
        order = list(range(ndim))
        order[first], order[second] = order[second], order[first]
        return order
    if name in ("movedim", "moveaxis"):
        named = [kwargs[k] for k in ("source", "destination") if k in kwargs]
        moved, targets = ([d % ndim for d in _listed(v)] for v in (*args[1:], *named))
        order = [d for d in range(ndim) if d not in moved]
        for target, source in sorted(zip(targets, moved, strict=True)):
            order.insert(target, source)
        return order
    return None


def _indexed(index, axes: Axes) -> Axes | None:
    """x[...]: an integer removes a dimension, None adds one, a slice keeps it."""
    items = index if isinstance(index, tuple) else (index,)
    used = sum(item is not None and item is not Ellipsis for item in items)
    result: list[str] = []
    at = 0
    for item in items:
        if item is None:
            result.append(SPACE)
        elif item is Ellipsis:
            result += axes[at : at + len(axes) - used]
            at += len(axes) - used
        elif isinstance(item, slice):
            result.append(axes[at])
            at += 1
        elif isinstance(item, int):
            at += 1
        else:  # a tensor or list of positions: leave it to the shapes
            return None
    return (*result, *axes[at:])


def _joined(axes: Sequence[str]) -> str:
    """What one dimension holds after these were merged into it."""
    for axis in (CHANNEL, SPACE, SUB, BATCH):  # channels first: flattening makes features
        if axis in axes:
            return axis
    return SPACE


def _split(axis: str, parts: int) -> list[str]:
    """What the pieces hold after one dimension was cut into several."""
    rest = {CHANNEL: SUB, SUB: SUB}.get(axis, SPACE)
    return [axis] + [rest] * (parts - 1)


def _flattened(args: tuple, kwargs: dict, axes: Axes) -> Axes:
    if not axes:
        return (CHANNEL,)
    start = kwargs.get("start_dim", args[1] if len(args) > 1 else 0) % len(axes)
    end = kwargs.get("end_dim", args[2] if len(args) > 2 else -1) % len(axes)
    return (*axes[:start], _joined(axes[start : end + 1]), *axes[end + 1 :])


def _reduced(name: str, args: tuple, kwargs: dict, axes: Axes) -> Axes:
    at = 2 if name in _DIM_COMES_SECOND else 1
    default = 0 if name == "unbind" else None
    dim = kwargs.get("dim", kwargs.get("axis", args[at] if len(args) > at else default))
    if dim is None:
        return ()
    removed = {d % len(axes) for d in _listed(dim)}
    return tuple(a for i, a in enumerate(axes) if i not in removed)


def _reshaped(shape: tuple[int, ...], axes: Axes, out_shape: tuple[int, ...]) -> Axes:
    """Carry axes through a reshape, matching runs of dimensions with the same element count."""
    if math.prod(shape) != math.prod(out_shape) or 0 in out_shape:
        return usual(len(out_shape))  # not a reshape, so there is nothing to go on
    result: list[str] = []
    i = j = 0
    while j < len(out_shape):
        if i == len(shape):  # only dimensions of size 1 are left to make
            result.append(SPACE)
            j += 1
            continue
        first_in, first_out = i, j
        before, after = shape[i], out_shape[j]
        while before != after:
            if before < after:
                i += 1
                before *= shape[i]
            else:
                j += 1
                after *= out_shape[j]
        result += _split(_joined(axes[first_in : i + 1]), j - first_out + 1)
        i += 1
        j += 1
    return tuple(result)
