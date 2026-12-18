import pickle

import numpy as np
import pytest

from pipeline import catalog, cover, meshops, model, subcutis
from pipeline.paths import BUILD

from .shapes import box, sphere


def _layer(V, F, cell=504):
    """A layer of one mesh, rigid on joint 0."""
    n = len(V)
    weights = np.zeros((n, 4), np.float32)
    weights[:, 0] = 1
    return model.Layer("test", V.astype(np.float32), np.zeros((n, 3), np.float32), np.zeros((n, 2), np.float32),
                       np.zeros((n, 4), np.uint16), weights, F.astype(np.uint32), np.full(n, cell, np.uint16),
                       np.ones(n, np.float32))  # fmt: skip


def test_a_cover_hides_what_lies_within_it():
    shown, hit = cover.through(_layer(*sphere(0.2)), [_layer(*box((-0.1,) * 3, (0.1,) * 3))], np.eye(4)[None])
    assert hit > 1000 and shown == 0


def test_what_comes_out_of_a_cover_shows():
    shown, hit = cover.through(_layer(*sphere(0.2)), [_layer(*box((-0.1,) * 3, (0.1, 0.3, 0.1)))], np.eye(4)[None])
    assert 0 < shown < hit


def test_the_cover_layers_and_their_cells():
    assert catalog.COVER == ("fat", "skin")
    structures = [s for s in catalog.load() if s.layer in catalog.COVER]
    for s in structures:
        lo, hi = catalog.CELL_RANGES[s.layer]
        assert lo <= s.cell < hi and s.side == "midline" and s.variants == ("full",)
    skin = [s for s in structures if s.layer == "skin"]
    assert len(skin) == 1 and skin[0].parts[0].element == "FJ2810"
    fat = [s.id for s in structures if s.layer == "fat"]
    assert fat == [sid for sid, _ in subcutis.depots()]  # every depot a structure, in the file's order


def test_every_segment_lies_in_one_depot_or_has_no_fat():
    covered = [k for _, segs in subcutis.depots() for k in segs]
    assert len(covered) == len(set(covered))
    bare = {subcutis.SEGMENTS[k] for k in set(range(len(subcutis.SEGMENTS))) - set(covered)}
    assert bare == {"head", "hand", "foot"}


@pytest.fixture(scope="module")
def built():
    path = BUILD / "cover.pkl"
    if not path.exists():
        pytest.skip("no build/cover.pkl: run `uv run python -m pipeline.cover`")
    return pickle.loads(path.read_bytes())


def test_closed_mirrored_layers(built):
    assert list(built.layers) == list(catalog.COVER)
    for name, layer in built.layers.items():
        V, F = layer.V.astype(np.float64), layer.F.astype(np.int64)
        assert meshops.edge_stats(F) == (0, 0), name
        assert meshops.volume(V, F) > 0, name
        assert np.allclose(layer.weights.sum(axis=1), 1, atol=1e-5), name
        for cell in np.unique(layer.cell):  # each structure its own mirror image (depots share their edges' places)
            cover.lite.mirror_map(V[layer.cell == cell])
    skin = built.layers["skin"]
    assert len(skin.F) <= cover.SKIN_TRIANGLES * 1.01
    assert len(np.unique(meshops.components(skin.F.astype(np.int64), len(skin.V)))) == 1


def test_the_fat_is_as_thick_as_the_literature(built):
    """Each depot's shell: its inner face lies under its outer one by the literature's fat of its segments."""
    fat = built.layers["fat"]
    for k, (sid, segs) in enumerate(subcutis.depots()):
        V = fat.V[fat.cell == catalog.CELL_RANGES["fat"][0] + k].astype(np.float64)
        n = len(V) // 2
        thick = np.linalg.norm(V[:n] - V[n:], axis=1) * 1000
        values = [subcutis.literature_fat(subcutis.SEGMENTS[s]) for s in segs]
        assert min(values) * 0.5 < np.median(thick) < max(values) * 1.5, (sid, np.median(thick), values)
        assert thick.min() > 0.2, sid  # the thinnest the literature has, blended towards bare hands and feet


def test_the_skin_covers_the_model_and_the_fat_at_rest(built):
    path = BUILD / "model.pkl"
    if not path.exists():
        pytest.skip("no build/model.pkl")
    m = pickle.loads(path.read_bytes())
    identity = np.tile(np.eye(4), (len(m.skeleton.names), 1, 1))
    shown, hit = cover.through(built.layers["skin"], [built.layers["fat"], *m.layers.values()], identity)
    assert shown / hit < 1e-4, f"{shown} of {hit} rays meet something else before the skin"


def test_every_segment_has_its_skin_and_its_fat():
    spec = subcutis.load()
    for name in subcutis.SEGMENTS:
        assert 1.0 < spec["skin"][name] < 3.5, name  # millimetres of epidermis and dermis
        assert 0 < subcutis.literature_fat(name) < 15, name
    assert subcutis.literature_fat("chest") == subcutis.literature_fat("abdomen") == spec["fat"]["front"]


def test_her_skin_and_fat_are_his_times_the_ratios():
    from pipeline import shape

    own = shape.load("female")["subcutis"]
    for name in subcutis.SEGMENTS:
        his, hers = subcutis.load("male")["skin"][name], subcutis.load("female")["skin"][name]
        assert np.isclose(hers, his * own["skin"].get(name, 1.0)), name
        ratio = subcutis.literature_fat(name, "female") / subcutis.literature_fat(name, "male")
        assert np.isclose(ratio, own["fat"].get(name, 1.0)), name
        assert 0.7 < own["skin"].get(name, 1.0) < 1.1 and 1.0 <= own["fat"].get(name, 1.0) < 3.0, name
