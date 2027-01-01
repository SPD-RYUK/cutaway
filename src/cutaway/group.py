"""Turn the recorded steps into the blocks of a diagram.

1. Steps that only adjust values (norm, activation, dropout) or reshape them fold into
   a neighbouring block.
2. The longest route from the input to an output is the main path, drawn left to right.
3. Every other route back into that path is a shortcut.
4. Neighbouring blocks of the same spatial size form a stage.
5. Identical composite modules in a row are drawn once and marked with how often they repeat.
"""

import itertools
import math
import warnings
from collections import Counter
from dataclasses import dataclass, replace

from cutaway.axes import CHANNEL, SPACE, SUB
from cutaway.graph import Graph, Kind, Node

_FOLDS_BACK = ("norm", "act", "dropout")
_LABEL_LIMIT = 48  # characters a shortcut label may have before it is summarised


@dataclass(frozen=True)
class Block:
    """One shape in the diagram."""

    kind: Kind
    label: str  # layer type, shown on "other" blocks and in the legend
    channels: int
    size: tuple[int, ...]  # spatial size, () for vectors
    activation: str | None  # several in a row are joined with " + "
    repeat: int  # how many identical composite modules this stands for
    stage: str
    node_ids: tuple[int, ...]
    unit: str = ""  # module path shared by the blocks that repeat together
    kernel: tuple[int, ...] = ()
    stride: tuple[int, ...] = ()
    tooltip: str = ""


@dataclass(frozen=True)
class Link:
    """A shortcut from one block to a later one."""

    source: int  # block index
    target: int
    label: str  # "" for identity, else what the data passes through on the way


@dataclass(frozen=True)
class Diagram:
    blocks: tuple[Block, ...]  # main path, left to right
    shortcuts: tuple[Link, ...]


@dataclass
class _Draft:
    """A block before we know whether it is on the main path."""

    head: Node  # the step that gives the block its kind and shape
    steps: list[Node]  # the head and everything folded into it
    preds: list[int]  # drafts that feed this one


def _fold(graph: Graph) -> tuple[list[_Draft], dict[int, int]]:
    """Merge helper steps into blocks. Returns the drafts and node id -> draft index."""
    drafts: list[_Draft] = []
    draft_of: dict[int, int] = {}
    used = {source for node in graph.nodes for source in node.inputs}
    # Reshapes are stepped over: their consumers connect to what fed them.
    stepped_over: dict[int, tuple[list[int], list[Node]]] = {}
    for node in graph.nodes:
        inputs: list[int] = []
        carried: list[Node] = []
        for source in node.inputs:
            if source in stepped_over:
                sources, reshapes = stepped_over[source]
                inputs += sources
                carried += reshapes
                stepped_over[source] = (sources, [])  # a reshape joins one block only
            else:
                inputs.append(source)
        if node.kind == "reshape" and node.id in used:
            stepped_over[node.id] = (inputs, [*carried, node])
            draft_of[node.id] = draft_of[inputs[0]]
            continue
        # A reshape that nothing uses belongs to what made it. An activation that changes
        # how many values there are (GLU halves them) stays visible as its own block.
        folds = node.kind == "reshape" or (
            node.kind in _FOLDS_BACK
            and len(inputs) == 1
            and math.prod(node.shape) == math.prod(graph.nodes[inputs[0]].shape)
        )
        if folds and len(inputs) == 1:
            draft_of[node.id] = draft_of[inputs[0]]
            drafts[draft_of[node.id]].steps += [*carried, node]
            continue
        preds = list(dict.fromkeys(draft_of[source] for source in inputs))
        draft_of[node.id] = len(drafts)
        drafts.append(_Draft(node, [*carried, node], preds))
    return drafts, draft_of


def _main_path(drafts: list[_Draft], ends: list[int]) -> list[int]:
    """The route from the input to one of the outputs that the diagram runs along.

    It passes as few blocks shrunk to 1×1 as it can, so that a squeeze-and-excite branch
    stays a side route. Otherwise it is the longest, counted in blocks and then steps.
    """
    length: list[tuple[int, int, int]] = []  # (-shrunk blocks, blocks, steps)
    previous: list[int | None] = []
    for draft in drafts:  # drafts only ever feed later drafts
        best = max(draft.preds, key=lambda p: length[p], default=None)
        shrunk, blocks, steps = (0, 0, 0) if best is None else length[best]
        size = _size(draft.head)
        shrunk -= bool(size) and all(n == 1 for n in size)
        length.append((shrunk, blocks + 1, steps + len(draft.steps)))
        previous.append(best)
    path = [max(ends, key=lambda end: length[end])]
    while (before := previous[path[-1]]) is not None:
        path.append(before)
    return path[::-1]


def _channels(node: Node) -> int:
    """How many features there are at each position; 1 if they were averaged away."""
    return math.prod(
        n for n, axis in zip(node.shape, node.axes, strict=True) if axis in (CHANNEL, SUB)
    )


def _size(node: Node) -> tuple[int, ...]:
    """The spatial size, such as height and width."""
    return tuple(n for n, axis in zip(node.shape, node.axes, strict=True) if axis == SPACE)


def _format_stride(stride: tuple[int, ...]) -> str:
    if not stride or all(s == 1 for s in stride):
        return ""
    if len(set(stride)) == 1:
        return f"s{stride[0]}"
    return "s" + "×".join(map(str, stride))


def _tooltip(head: Node, steps: list[Node]) -> str:
    """Short human-readable summary of a block for hover tooltips."""
    channels = _channels(head)
    size = _size(head)
    size_text = "×".join(map(str, size))
    if head.kind == "input":
        parts = ["input", f"{channels} ch"]
        if size_text:
            parts.append(size_text)
        return " · ".join(parts)

    parts: list[str] = []
    if head.name:
        parts.append(head.name)
    if head.kind in ("conv", "deconv"):
        desc = head.type_name
        if head.kernel:
            desc += f" {'×'.join(map(str, head.kernel))}"
        stride_text = _format_stride(head.stride)
        if stride_text:
            desc += f" {stride_text}"
        parts.append(desc)
    else:
        parts.append(head.type_name)
    parts.append(f"{channels} ch")
    if size_text:
        parts.append(size_text)
    text = " · ".join(parts)
    folded = list(dict.fromkeys(step.type_name for step in steps if step.id != head.id))
    if folded:
        text += f" (+ {', '.join(folded)})"
    return text


def _with_repeat_tooltip(block: Block, total: int) -> str:
    base = block.tooltip
    suffix = f" (×{block.repeat})"
    if block.repeat > 1 and base.endswith(suffix):
        base = base[: -len(suffix)]
    return f"{base} (×{total})"


def _describe(node: Node) -> str:
    if node.kind in ("conv", "deconv"):
        kernel = "×".join(map(str, node.kernel))
        return f"{kernel} {node.kind}, {_channels(node)}"
    if node.kind == "linear":
        return f"linear, {_channels(node)}"
    return node.type_name if node.kind == "other" else node.kind


def _shape_change(source: Node, target: Node) -> str:
    """The label for a shortcut with no layers on it that arrives in a different shape.

    A CIFAR ResNet does this by skipping pixels and padding channels.
    """
    before, after = _size(source), _size(target)
    if target.kind in ("add", "multiply"):
        before, after = (_channels(source), *before), (_channels(target), *after)
    if target.kind not in ("add", "multiply", "concat") or before == after:
        return ""
    return " → ".join("×".join(map(str, shape)) for shape in (before, after))


def _branch_label(drafts: list[_Draft], branch: set[int]) -> str:
    """What a side route passes through, short enough to write on its arc."""
    order = sorted(branch)
    chain = not branch.intersection(drafts[order[0]].preds) and all(
        branch.intersection(drafts[b].preds) == {a} for a, b in itertools.pairwise(order)
    )
    parts = []
    for text, run in itertools.groupby(_describe(drafts[i].head) for i in order):
        count = len(list(run))
        parts.append(f"{text} (×{count})" if count > 1 else text)
    label = (" → " if chain else "; ").join(parts)  # an arrow would claim a sequence
    if len(label) <= _LABEL_LIMIT:
        return label
    return f"{len(order)} steps, ending in {parts[-1]}"


def _shortcuts(drafts: list[_Draft], path: list[int]) -> tuple[list[Link], set[int]]:
    """Every way into a main-path block other than from the block before it.

    Also returns the drafts that are shown: the main path and the branches in the labels.
    """
    position = {draft: index for index, draft in enumerate(path)}
    links: list[Link] = []
    shown = set(path)
    for target, draft in enumerate(path[1:], start=1):
        for pred in drafts[draft].preds:
            if pred == path[target - 1]:
                continue
            # Walk back from here until the branch rejoins the main path.
            branch: set[int] = set()
            sources: set[int] = set()
            queue = [pred]
            while queue:
                current = queue.pop()
                if current in position:
                    sources.add(position[current])
                elif current not in branch:
                    branch.add(current)
                    queue += drafts[current].preds
            shown |= branch
            if branch:
                label = _branch_label(drafts, branch)
            else:
                label = _shape_change(drafts[pred].head, drafts[draft].head)
            links += [Link(source, target, label) for source in sorted(sources)]
    return links, shown  # identical parallel branches each keep their own link


def _module_path(node: Node) -> list[str]:
    """Where a step ran in the module tree, outermost first; empty in the model's own forward."""
    if node.name != node.type_name:  # a layer has its own place in the tree
        return node.name.split(".")
    return node.scope.split(".") if node.scope else []


def _majority(run: list[Node], under: list[str]) -> str:
    """The module just below ``under`` that holds at least half of the run's blocks, or ""."""
    depth = len(under)
    counts = Counter(
        path[depth]
        for path in map(_module_path, reversed(run))  # reversed: a tie goes to the later one
        if len(path) > depth and path[:depth] == under and not path[depth].isdigit()
    )
    name, count = counts.most_common(1)[0] if counts else ("", 0)
    return name if count * 2 >= counts.total() else ""


def _stage_names(heads: list[Node]) -> list[str]:
    """A stage name for every block: runs of equal spatial size, named after their module."""
    runs = [list(run) for _, run in itertools.groupby(heads, key=_size)]
    chosen = [[name] if (name := _majority(run, [])) else [] for run in runs]
    # While runs share a name, look one level deeper, so that a wrapper such as
    # self.backbone or DataParallel doesn't hide layer1, layer2...
    while True:
        taken = Counter(tuple(path) for path in chosen)
        deeper = {
            i: name
            for i, (run, path) in enumerate(zip(runs, chosen, strict=True))
            if path and taken[tuple(path)] > 1 and (name := _majority(run, path))
        }
        if not deeper:
            break
        for i, name in deeper.items():
            chosen[i] = [*chosen[i], name]
    candidates = []
    for i, path in enumerate(chosen):
        # A name that also covers another stage would say too much about this one.
        covers = any(j != i and other[: len(path)] == path for j, other in enumerate(chosen))
        candidates.append(path[-1] if path and not covers else "")
    taken_names = Counter(candidates)
    names: list[str] = []
    number = 0
    for run, candidate in zip(runs, candidates, strict=True):
        if [node.kind for node in run] == ["input"]:
            name = "input"
        else:
            number += 1
            name = candidate if candidate and taken_names[candidate] == 1 else f"stage {number}"
        names += [name] * len(run)
    return names


def _leaks(instance: list[int], may_feed: set[int], links: list[Link]) -> bool:
    """Whether a shortcut takes a value out of this instance that collapsing would lose."""
    inner, last = set(instance[:-1]), instance[-1]
    return any(
        (link.source in inner and link.target not in instance)
        or (link.source == last and link.target not in may_feed)
        for link in links
    )


def _from_elsewhere(node: Node, module: tuple[str, ...]) -> bool:
    """A norm of another module, such as the one that opens ConvNeXt's next stage."""
    scope = node.scope.split(".")
    return node.kind == "norm" and bool(node.scope) and scope[: len(module)] != list(module)


def _signature(
    instance: list[int],
    module: tuple[str, ...],
    blocks: list[Block],
    links: list[Link],
    graph: Graph,
) -> tuple[object, ...]:
    """Everything that must match for two module instances to be drawn as one."""
    start = instance[0]
    before = blocks[start - 1]
    steps = tuple(
        tuple(
            (n.type_name, n.shape, n.kernel, n.config)
            for n in (graph.nodes[i] for i in blocks[index].node_ids)
            if not _from_elsewhere(n, module)
        )
        for index in instance
    )
    incoming = tuple(  # not a set: two identical branches differ from one
        sorted(
            (link.source - start, link.target - start, link.label)
            for link in links
            if link.target in instance
        )
    )
    return (before.channels, before.size), steps, incoming


def _collapse(
    blocks: list[Block], links: list[Link], heads: list[Node], graph: Graph
) -> tuple[list[Block], list[Link], list[Node]]:
    """Draw identical sibling modules in a row once, working from the innermost outwards."""
    scopes = [head.scope.split(".") if head.scope else [] for head in heads]
    for depth in range(max(map(len, scopes)), 0, -1):
        runs = [
            (module, list(run))
            for module, run in itertools.groupby(
                range(len(blocks)),
                key=lambda i: tuple(scopes[i][:depth]) if len(scopes[i]) >= depth else None,
            )
        ]
        repeats: dict[int, tuple[int, str]] = {}  # kept block -> (repeat, unit)
        stands_for: dict[int, int] = {}  # dropped block -> the kept block in its place
        at = 0
        while at < len(runs):
            module, first = runs[at]
            members = [first]
            for sibling, run in runs[at + 1 :]:
                if module is None or sibling is None or sibling[:-1] != module[:-1]:
                    break
                # Repeat counts only add up for single blocks. Folding "A A B, A A B"
                # would claim four A then two B, so larger modules must not hold repeats.
                if len(first) > 1 and any(blocks[i].repeat > 1 for i in (*first, *run)):
                    break
                previous = members[-1]
                kept_shape = _signature(first, module, blocks, links, graph)
                if _signature(run, sibling, blocks, links, graph) != kept_shape:
                    break
                if _leaks(previous, {*previous, *run}, links):
                    break
                if _leaks(run, set(range(len(blocks))), links):
                    break
                members.append(run)
            if len(members) > 1:
                for offset, index in enumerate(first):
                    total = sum(blocks[member[offset]].repeat for member in members)
                    repeats[index] = (total, ".".join(module or ()))
                    stands_for |= {member[offset]: index for member in members[1:]}
            at += len(members)
        kept = [i for i in range(len(blocks)) if i not in stands_for]
        new_index = {old: new for new, old in enumerate(kept)}
        links = [
            Link(
                new_index[stands_for.get(link.source, link.source)],
                new_index[link.target],
                link.label,
            )
            for link in links
            if link.target not in stands_for
        ]
        blocks = [
            replace(
                blocks[i],
                repeat=repeats[i][0],
                unit=repeats[i][1],
                tooltip=_with_repeat_tooltip(blocks[i], repeats[i][0]),
            )
            if i in repeats
            else blocks[i]
            for i in kept
        ]
        scopes = [scopes[i] for i in kept]
        heads = [heads[i] for i in kept]
    return blocks, links, heads


def group(graph: Graph, *, collapse: bool = True) -> Diagram:
    """Group the steps of a forward pass into blocks and shortcuts.

    With ``collapse=False`` every block is kept, even when modules repeat.
    """
    drafts, draft_of = _fold(graph)
    ends = list(dict.fromkeys(draft_of[output] for output in graph.outputs))
    path = _main_path(drafts, ends)
    links, shown = _shortcuts(drafts, path)
    if not shown.issuperset(ends):
        warnings.warn(
            "cutaway draws the path to one output. Branches that only lead to other "
            "outputs are left out of the diagram.",
            stacklevel=3,  # the line that called draw()
        )
    heads = [drafts[i].head for i in path]
    blocks = [
        Block(
            kind=head.kind,
            label=head.type_name,
            channels=_channels(head),
            size=_size(head),
            activation=" + ".join(
                s.type_name for s in drafts[i].steps if s.kind == "act" and s is not head
            )
            or None,
            repeat=1,
            stage="",
            node_ids=tuple(sorted(step.id for step in drafts[i].steps)),
            kernel=head.kernel,
            stride=head.stride,
            tooltip=_tooltip(head, drafts[i].steps),
        )
        for i, head in zip(path, heads, strict=True)
    ]
    if collapse:
        blocks, links, heads = _collapse(blocks, links, heads, graph)
    # Stages are named last, so that their numbers count only what is drawn.
    blocks = [replace(b, stage=s) for b, s in zip(blocks, _stage_names(heads), strict=True)]
    return Diagram(tuple(blocks), tuple(sorted(links, key=lambda x: (x.target, x.source))))
