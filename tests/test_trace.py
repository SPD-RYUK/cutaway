from typing import cast

import pytest
import torch
from models import AlwaysUpdates, HandWrittenConv, Residual, TinyCNN, TinyUNet, Wrapped
from torch import nn

from cutaway import TraceError
from cutaway.trace import trace


def test_trace_records_each_layer_with_shape():
    g = trace(TinyCNN(), (3, 32, 32))
    assert [n.kind for n in g.nodes] == [
        "input",
        "conv",
        "norm",
        "act",
        "pool",
        "conv",
        "act",
        "pool",
        "reshape",
        "linear",
    ]
    assert (g.nodes[1].name, g.nodes[1].shape) == ("conv1", (1, 8, 32, 32))
    assert g.nodes[-1].shape == (1, 10)
    assert g.nodes[5].inputs == (g.nodes[4].id,)
    assert g.outputs == (g.nodes[-1].id,)


def test_in_place_add_has_two_inputs():
    add = next(n for n in trace(Residual(), (3, 16, 16)).nodes if n.kind == "add")
    assert len(add.inputs) == 2


def test_concat_joins_encoder_and_decoder():
    g = trace(TinyUNet(), (1, 32, 32))
    cat = next(n for n in g.nodes if n.kind == "concat")
    assert cat.shape == (1, 16, 32, 32) and len(cat.inputs) == 2


def test_reused_module_gives_one_node_per_call():
    names = [n.name for n in trace(Residual(), (3, 16, 16)).nodes if n.type_name == "ReLU"]
    assert len(names) == 2


@pytest.mark.parametrize("wrap", [lambda y: (y, y), lambda y: {"out": y}])
def test_tuple_and_dict_outputs(wrap):
    g = trace(Wrapped(TinyCNN(), wrap), (3, 32, 32))
    assert set(g.outputs) == {g.nodes[-1].id}


def test_model_is_left_as_it_was():
    model = TinyCNN().train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    trace(model, (3, 32, 32))
    assert model.training
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_layers_frozen_in_eval_stay_frozen():
    model = TinyCNN().train()
    model.bn.eval()
    trace(model, (3, 32, 32))
    assert model.training and not model.bn.training


def test_lazy_layers_stay_uninitialised():
    model = nn.Sequential(nn.LazyConv2d(4, 3), nn.ReLU())
    graph = trace(model, (3, 8, 8))
    assert graph.nodes[1].shape == (1, 4, 6, 6)
    assert isinstance(model[0].weight, nn.parameter.UninitializedParameter)


def test_double_precision_model():
    assert trace(TinyCNN().double(), (3, 32, 32)).nodes[-1].shape == (1, 10)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_model_on_mps():
    assert trace(TinyCNN().to("mps"), (3, 32, 32)).nodes[-1].shape == (1, 10)


def test_wrong_input_size_names_the_layer():
    with pytest.raises(TraceError, match=r"conv1.*\(1, 1, 32, 32\)"):
        trace(TinyCNN(), (1, 32, 32))


def test_output_that_ignores_the_input_is_an_error():
    with pytest.raises(TraceError, match="output"):
        trace(Wrapped(TinyCNN(), lambda y: torch.ones(2)), (3, 32, 32))


@pytest.mark.parametrize("model", [nn.Sequential(nn.Conv2d(1, 4, 3)), HandWrittenConv()])
def test_input_size_without_channels_is_an_error(model):
    # A convolution accepts (1, 8, 8) as one unbatched image, so every shape would be misread.
    with pytest.raises(TraceError, match="channels"):
        trace(model, (8, 8))


def test_model_is_left_as_it_was_after_a_failed_trace():
    model = TinyCNN().train()
    with pytest.raises(TraceError):
        trace(model, (1, 32, 32))
    assert model.training
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


class Upsample(nn.Module):
    """The same name as torch's layer, as many U-Nets use for a block with a convolution."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(8, 4, 3, padding=1)

    def forward(self, x):
        return self.conv(nn.functional.interpolate(x, scale_factor=2))


class Linear(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.Sequential(nn.Conv2d(8, 8, 1), nn.Conv2d(8, 4, 1))

    def forward(self, x):
        return self.convs(x)


class Softmax(Linear):
    pass


@pytest.mark.parametrize(("block", "convolutions"), [(Upsample, 2), (Linear, 3), (Softmax, 3)])
def test_a_custom_module_named_like_a_torch_layer_is_opened(block, convolutions):
    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), block())
    graph = trace(model, (3, 8, 8))
    assert sum(n.kind == "conv" for n in graph.nodes) == convolutions


def test_a_failing_operation_is_named_with_the_shapes_it_got():
    with pytest.raises(TraceError, match=r"cat\(\).*\(1, 8, 33, 33\), \(1, 8, 32, 32\)"):
        trace(TinyUNet(), (1, 33, 33))


def test_a_compiled_model_can_be_drawn():
    wrapper = cast(nn.Module, torch.compile(TinyCNN()))
    compiled = trace(wrapper, (3, 32, 32))
    assert [n.name for n in compiled.nodes] == [n.name for n in trace(TinyCNN(), (3, 32, 32)).nodes]


def test_buffers_are_restored_even_if_forward_insists_on_updating_them():
    model = AlwaysUpdates()
    trace(model, (3, 8, 8))
    assert torch.equal(model.mean, torch.zeros(4)) and torch.equal(model.var, torch.ones(4))


@pytest.mark.parametrize("input_size", [224, (), (3, 224.0, 224), (3, -1, 224), "3x224x224"])
def test_an_input_size_that_is_not_a_shape_is_explained(input_size):
    with pytest.raises(TraceError, match=r"input_size.*\(3, 224, 224\)"):
        trace(TinyCNN(), input_size)


def test_batched_tensor_input_is_used_without_adding_a_batch_dim():
    x = torch.randn(2, 3, 32, 32)
    g = trace(TinyCNN(), x)
    assert g.nodes[0].shape == (2, 3, 32, 32)
    assert g.nodes[1].shape == (2, 8, 32, 32)
    assert g.nodes[-1].shape == (2, 10)


@pytest.mark.parametrize("bad_tensor", [torch.tensor(1.0), torch.zeros(0, 3, 8, 8)])
def test_invalid_tensor_input_raises_trace_error(bad_tensor):
    with pytest.raises(TraceError, match="input_size tensor"):
        trace(TinyCNN(), bad_tensor)


def test_leading_batch_tuple_gives_explicit_hint():
    with pytest.raises(
        TraceError,
        match=(
            r"Did you include the batch size\?.*"
            r"without a leading 1, or pass a batched torch\.Tensor directly\."
        ),
    ):
        trace(TinyCNN(), (1, 3, 32, 32))


def test_conv_stride_is_recorded_for_modules_and_functionals():
    class FunctionalConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(4, 3, 3, 3))
            self.tail = nn.Identity()  # ensure the module is opened rather than treated as a leaf

        def forward(self, x):
            return self.tail(nn.functional.conv2d(x, self.weight, stride=(2, 1), padding=1))

    mod_graph = trace(nn.Sequential(nn.Conv2d(3, 4, 3, stride=2, padding=1)), (3, 16, 16))
    assert mod_graph.nodes[1].kernel == (3, 3)
    assert mod_graph.nodes[1].stride == (2, 2)

    fn_graph = trace(FunctionalConv(), (3, 16, 16))
    assert fn_graph.nodes[1].kernel == (3, 3)
    assert fn_graph.nodes[1].stride == (2, 1)


@pytest.mark.skipif(not hasattr(nn, "RMSNorm"), reason="no nn.RMSNorm")
def test_rmsnorm_is_recorded_as_norm():
    model = nn.Sequential(nn.Linear(8, 8), nn.RMSNorm(8))
    g = trace(model, (8,))
    assert [n.kind for n in g.nodes] == ["input", "linear", "norm"]


def test_timm_leaf_modules_and_fused_norm_act():
    from cutaway.group import group

    class DropPath(nn.Module):
        def forward(self, x):
            return x

    DropPath.__module__ = "timm.layers.drop"

    class LayerNorm2d(nn.Module):
        def forward(self, x):
            return x

    LayerNorm2d.__module__ = "timm.layers.norm"

    class BatchNormAct2d(nn.BatchNorm2d):
        def __init__(self, num_features):
            super().__init__(num_features)
            self.act = nn.ReLU()

        def forward(self, input):
            return self.act(super().forward(input))

    BatchNormAct2d.__module__ = "timm.layers.norm_act"

    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        BatchNormAct2d(8),
        LayerNorm2d(),
        DropPath(),
    )
    g = trace(model, (3, 16, 16))
    assert [n.kind for n in g.nodes] == ["input", "conv", "norm", "act", "norm", "dropout"]
    d = group(g)
    assert [b.kind for b in d.blocks] == ["input", "conv"]
    assert d.blocks[1].activation == "ReLU"
