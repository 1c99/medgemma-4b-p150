"""VisionTower control flow on the host, no device."""

from types import SimpleNamespace


def fake_tower(n_layers=4):
    from tt_medgemma.tt.vision import VisionTower

    t = object.__new__(VisionTower)
    t.n_layers = n_layers
    t.ttnn = SimpleNamespace(deallocate=lambda x: None)
    t.embed = lambda px: "emb"
    t.run_block = lambda i, x: f"b{i}"
    t.post_layernorm = lambda x: "ln"
    t.project = lambda x: "proj"
    t.to_device = lambda x: x
    return t


def test_forward_runs_every_block_and_the_head():
    seen = []
    assert fake_tower().forward(None, on_stage=lambda s, x: seen.append(s)) == "proj"
    assert seen == ["vision.embeddings"] + [f"vision.layer{i:02d}" for i in range(4)] + ["vision.post_layernorm", "mm_projector"]


def test_forward_n_blocks_stops_after_that_many_blocks_without_the_head():
    """A chained negative control needs only the first blocks (run_vision_stages.py --mode chain --blocks 1)."""
    seen = []
    assert fake_tower().forward(None, on_stage=lambda s, x: seen.append(s), n_blocks=1) == "b0"
    assert seen == ["vision.embeddings", "vision.layer00"]
