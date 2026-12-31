from models import TinyCNN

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
