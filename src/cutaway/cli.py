"""Command-line interface for cutaway."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import re
import sys
import uuid
import webbrowser
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any


@contextmanager
def _temp_sys_path(entry: str, *, prepend: bool = False) -> Generator[None]:
    if entry in sys.path:
        yield
        return
    if prepend:
        sys.path.insert(0, entry)
    else:
        sys.path.append(entry)
    try:
        yield
    finally:
        try:
            sys.path.remove(entry)
        except ValueError:
            pass


def _parse_target(target: str) -> tuple[str, str]:
    """Split ``module:Symbol`` or ``path/to/file.py:Symbol`` into its two parts."""
    if ":" not in target:
        raise ValueError(
            f"invalid target '{target}'; expected 'module:Symbol' or 'path/to/file.py:Symbol'"
        )
    module_ref, symbol_name = target.rsplit(":", 1)
    module_ref = module_ref.strip()
    symbol_name = symbol_name.strip()
    if not module_ref or not symbol_name or any(not part for part in symbol_name.split(".")):
        raise ValueError(
            f"invalid target '{target}'; expected 'module:Symbol' or 'path/to/file.py:Symbol'"
        )
    return module_ref, symbol_name


def _parse_input_size(raw: str) -> tuple[int, ...]:
    """Parse a shape like ``3,224,224``, ``3x224x224``, or ``3×224×224``."""
    text = raw.strip()
    if not text:
        raise ValueError("input size cannot be empty; expected e.g. 3,224,224 or 3x224x224")
    separators = {ch.lower() for ch in text if ch in ",xX×"}
    if len(separators) > 1:
        raise ValueError(
            f"invalid input size '{raw}'; do not mix separators (use e.g. 3,224,224 or 3x224x224)"
        )
    dims: list[int] = []
    for part in re.split(r"[,xX×]", text):
        token = part.strip()
        if not token or not token.isascii() or not token.isdigit():
            raise ValueError(
                f"invalid input size '{raw}'; expected positive integers "
                "like 3,224,224 or 3x224x224"
            )
        value = int(token)
        if value <= 0:
            raise ValueError(
                f"invalid input size '{raw}'; all dimensions must be positive integers"
            )
        dims.append(value)
    return tuple(dims)


def _load_module(module_ref: str) -> Any:
    """Import a dotted module name or load a Python file by path."""
    candidate = Path(module_ref)
    is_file = module_ref.endswith(".py") or "/" in module_ref or "\\" in module_ref
    if is_file or candidate.is_file():
        file_path = candidate.expanduser().resolve()
        if not file_path.is_file():
            raise FileNotFoundError(f"model file not found: '{module_ref}'")
        mod_name = f"_cutaway_target_{uuid.uuid4().hex}"
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"could not load module from '{file_path}'")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        with _temp_sys_path(str(file_path.parent), prepend=True):
            try:
                spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(mod_name, None)
                raise
        return module

    cwd = str(Path.cwd())
    if "" in sys.path or cwd in sys.path:
        return importlib.import_module(module_ref)
    with _temp_sys_path(cwd, prepend=False):
        return importlib.import_module(module_ref)


def _resolve_model(module_ref: str, symbol_name: str, target: str) -> Any:
    """Load ``module_ref`` and return the resolved ``nn.Module`` instance."""
    module = _load_module(module_ref)
    obj: Any = module
    for attr in symbol_name.split("."):
        obj = getattr(obj, attr)

    # Import torch.nn lazily so `cutaway --help` stays fast without PyTorch.
    from torch import nn

    if isinstance(obj, nn.Module):
        return obj
    if callable(obj):
        instance = obj()
        if not isinstance(instance, nn.Module):
            raise TypeError(
                f"'{target}' returned {type(instance).__name__}, expected a torch.nn.Module"
            )
        return instance
    raise TypeError(f"'{target}' is {type(obj).__name__}, expected a torch.nn.Module or callable")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cutaway",
        description="Draw a PyTorch CNN as a 3D architecture diagram.",
    )
    parser.add_argument(
        "target",
        help="Model reference as module:Symbol or path/to/file.py:Symbol.",
    )
    parser.add_argument(
        "-s",
        "--input-size",
        required=True,
        help="Input tensor shape without batch size, e.g. 3,224,224 or 3x224x224.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output file path (.svg, .png, .pdf, .tex). Defaults to <Symbol>.svg.",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Optional title displayed above the diagram.",
    )
    parser.add_argument(
        "--no-collapse",
        action="store_false",
        dest="collapse",
        default=True,
        help="Expand identical repeated modules instead of collapsing them with ×N.",
    )
    parser.add_argument(
        "--theme",
        choices=("light", "dark", "grayscale"),
        default="light",
        help="Color theme for the diagram (default: light).",
    )
    parser.add_argument(
        "--transparent",
        action="store_true",
        help="Render with a transparent background.",
    )
    parser.add_argument(
        "--show-kernels",
        action="store_true",
        help="Annotate convolution blocks with kernel sizes.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="Raster scale factor for PNG output (default: 2.0).",
    )
    parser.add_argument(
        "--snippet",
        action="store_true",
        help="Save TikZ (.tex) output as an embeddable snippet instead of a standalone document.",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the saved diagram after writing it.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``cutaway`` CLI."""
    args = _build_parser().parse_args(argv)
    try:
        module_ref, symbol_name = _parse_target(args.target)
        input_size = _parse_input_size(args.input_size)
        default_name = f"{symbol_name.rsplit('.', 1)[-1]}.svg"
        output_path = Path(args.output) if args.output is not None else Path(default_name)

        model = _resolve_model(module_ref, symbol_name, args.target)

        from cutaway.figure import draw
        from cutaway.trace import TraceError

        try:
            figure = draw(
                model,
                input_size,
                title=args.title,
                collapse=args.collapse,
                theme=args.theme,
                transparent=args.transparent,
                show_kernels=args.show_kernels,
            )
            saved = figure.save(
                output_path,
                scale=args.scale,
                standalone=not args.snippet,
            )
        except TraceError as exc:
            print(f"cutaway: {exc}", file=sys.stderr)
            return 2
    except (
        ValueError,
        ImportError,
        FileNotFoundError,
        RuntimeError,
        AttributeError,
        TypeError,
    ) as exc:
        print(f"cutaway: {exc}", file=sys.stderr)
        return 2

    if args.open:
        webbrowser.open(saved.resolve().as_uri())
    print(saved)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
