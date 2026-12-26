import copy
import dataclasses
import pickle

import numpy as np
import pytest

from pipeline import catalog, meshops, model, patches, voxel
from pipeline.checks import regions
from pipeline.paths import BUILD
from tests.shapes import chain_skeleton

H = 0.0025
COVER = ((-0.13, -0.03, 0.0), (-0.01, 0.13, 0.02))  # a slab, its front at z = 20 mm, tiled in 5 mm squares
DEEP = ((-0.08, 0.03, -0.02), (-0.06, 0.07, 0.0))  # beneath it, under 4 x 8 of the squares
DEEP_MESH = ((-0.079, 0.031, -0.019), (-0.061, 0.069, -0.001))  # its surface, apart from the slab's


def structure(sid, cell, layer="muscles"):
    return catalog.Structure(sid, cell, layer, "paired", "g", {"la": sid, "en": sid, "de": sid}, generate="x")


STRUCTURES = [structure("cover", 128), structure("other", 130), structure("deep", 132), structure("deeper", 134),
              structure("bone", 0, "bones")]  # fmt: skip
CELL = {s.id: s.cell for s in STRUCTURES}


def tiled_box(lo, hi, tile=0.005):
    """Closed, outward-oriented box whose sides are tiled in squares of `tile`, two triangles each."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    Vs, Fs, offset = [], [], 0
    for axis in range(3):
        u, v = [a for a in range(3) if a != axis]
        tu = np.linspace(lo[u], hi[u], round((hi[u] - lo[u]) / tile) + 1)
        tv = np.linspace(lo[v], hi[v], round((hi[v] - lo[v]) / tile) + 1)
        for side in (lo, hi):
            P = np.zeros((len(tu), len(tv), 3))
            P[..., axis], P[..., u], P[..., v] = side[axis], tu[:, None], tv[None, :]
            idx = offset + np.arange(P.shape[0] * P.shape[1]).reshape(P.shape[:2])
            a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
            F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
            outward = 1 if side is hi else -1
            if np.cross(np.eye(3)[u], np.eye(3)[v])[axis] != outward:
                F = F[:, ::-1]
            Vs.append(P.reshape(-1, 3))
            Fs.append(F)
            offset += len(Vs[-1])
    return meshops.weld(np.concatenate(Vs), np.concatenate(Fs))


def scene(name="body"):
    """Both sides of the slab and the deep box as one layer, and the right half of the lattice beneath them."""
    parts = [(tiled_box(*COVER), "cover"), (tiled_box(*DEEP_MESH, tile=0.006), "deep")]
    Vs, Fs, cells, offset = [], [], [], 0
    for (V, F), sid in parts:
        for left in (False, True):
            W, G = meshops.mirror_x(V, F) if left else (V, F)
            Vs.append(W)
            Fs.append(G + offset)
            cells.append(np.full(len(W), CELL[sid] + left, np.uint16))
            offset += len(W)
    V, F, cell = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(cells)
    n = len(V)
    occlusion = np.full(n, 0.5, np.float32)
    layer = model.Layer(name, V.astype(np.float32), meshops.vertex_normals(V, F).astype(np.float32),
                        model.uv_for(cell, occlusion), np.zeros((n, 4), np.uint16),
                        np.tile(np.float32([1, 0, 0, 0]), (n, 1)), F.astype(np.uint32), cell, occlusion)  # fmt: skip
    instances = [model.Instance(i, s, c, side) for s in STRUCTURES for i, c, side in s.instances]
    m = model.Model(chain_skeleton(), {name: layer}, instances)
    grid = voxel.Grid((-56, -16, -24), (56, 72, 40), H)  # x from -0.14 to the midline
    label = np.zeros(grid.shape, np.uint16)
    ids = ["cover", "other", "deep", "deeper", "bone", "intercostals"]
    lattice = patches.Lattice(grid, label, np.zeros(grid.shape, bool), ids)
    fill(lattice, COVER, 1)
    fill(lattice, DEEP, 3)
    return m, lattice


def fill(lattice, box, value):
    lo, hi = (np.round(np.asarray(b) / H).astype(int) - lattice.grid.lo for b in box)
    lattice.label[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = value


def entry(deep, covering, depth=30, variants=("full", "lite")):
    return patches.Entry(tuple(deep), depth, tuple(variants),
                         tuple(patches.Covering(s, c, tuple(variants)) for s, c in covering))  # fmt: skip


@pytest.fixture
def exact(monkeypatch):
    """Regions as the rays reach them, face by face: no averaging and nothing that sticks out (the cut itself)."""
    monkeypatch.setattr(patches, "SMOOTH", 1e-4)
    monkeypatch.setattr(patches, "OUTLINE", 1e-4)


@pytest.fixture
def uncut(monkeypatch):
    """The faces keep their edges: a region's faces counted as the rays reach them, before the cut."""
    monkeypatch.setattr(patches, "_along", lambda layer, cell, *_, **__: (layer, cell, None))


def centres(layer, cell):
    """Centres of the faces of a cell."""
    return layer.V[layer.F[layer.cell[layer.F[:, 0]] == cell]].mean(1)


def pieces(layer, cell):
    """Number of pieces the faces of a cell make, joined across edges."""
    from scipy import sparse
    from scipy.sparse import csgraph

    faces = np.flatnonzero(layer.cell[layer.F[:, 0]] == cell)
    _, welded = patches._weld(layer.V.astype(np.float64), layer.F.astype(np.int64))
    a, b = patches._adjacent(welded[faces])[1]
    graph = sparse.coo_matrix((np.ones(len(a)), (a, b)), (len(faces),) * 2)
    return csgraph.connected_components(graph, directed=False)[0]


def test_a_slab_over_a_deep_box_shows_it_on_the_faces_above_it_and_copies_only_their_border_vertices(exact, uncut):
    m, lattice = scene()
    before = m.layers["body"]
    found = patches.apply(m, "lite", [entry(["deep"], [("cover", 334)])], lattice)
    assert found == [
        {"cell": 334, "covering": "cover_r", "deep": ["deep_r"], "variants": ["full", "lite"], "faces": 64},
        {"cell": 335, "covering": "cover_l", "deep": ["deep_l"], "variants": ["full", "lite"], "faces": 64},
    ]
    after = m.layers["body"]
    assert np.array_equal(after.V[after.F], before.V[before.F])  # no new triangles, nothing moved
    old, new = before.cell[before.F[:, 0]], after.cell[after.F[:, 0]]
    patched = new != old
    assert set(new[patched]) == {334, 335} and set(old[patched]) == {CELL["cover"], CELL["cover"] + 1}
    centre = after.V[after.F[patched]].mean(1)
    assert np.allclose(centre[:, 2], 0.02)  # the front of the slab, over the deep box
    assert ((np.abs(centre[:, 0]) > 0.06) & (np.abs(centre[:, 0]) < 0.08)).all()
    assert ((centre[:, 1] > 0.03) & (centre[:, 1] < 0.07)).all()
    # a 4 x 8 patch has 45 vertices, 24 on its border: those are copied, on each side
    assert len(after.V) == len(before.V) + 48
    assert np.array_equal(after.V[: len(before.V)], before.V)
    assert np.array_equal(after.cell[after.F], np.repeat(new[:, None], 3, axis=1))  # a face is one cell
    assert np.allclose(after.UV[:, 0], (after.cell + 0.5) / catalog.PALETTE_CELLS)
    assert np.array_equal(after.UV[after.F, 1], before.UV[before.F, 1])
    assert np.array_equal(after.weights[after.F], before.weights[before.F])
    assert after.F.dtype == before.F.dtype and after.cell.dtype == before.cell.dtype


def area(layer):
    V = layer.V[layer.F].astype(np.float64)
    return 0.5 * np.linalg.norm(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), axis=1).sum()


def test_applying_twice_changes_nothing_more(exact, uncut):
    m, lattice = scene()
    entries = [entry(["deep"], [("cover", 334)])]
    patches.apply(m, "lite", entries, lattice)
    first = m.layers["body"]
    assert [p["faces"] for p in patches.apply(m, "lite", entries, lattice)] == [64, 64]
    assert np.array_equal(m.layers["body"].F, first.F) and np.array_equal(m.layers["body"].cell, first.cell)


def test_the_rib_cage_between_them_blocks_the_patch_and_too_little_depth_does_not_reach(exact):
    m, lattice = scene()
    assert [p["faces"] for p in patches.apply(m, "lite", [entry(["deep"], [("cover", 334)], depth=15)], lattice)] == [
        0, 0]  # fmt: skip
    for wall in (5, 6):  # bone, and what closes the rib cage between the bones
        m, lattice = scene()
        fill(lattice, ((-0.08, 0.03, -0.0025), (-0.06, 0.07, 0.0)), wall)
        assert [p["faces"] for p in patches.apply(m, "lite", [entry(["deep"], [("cover", 334)])], lattice)] == [0, 0]


def test_a_model_without_the_deep_structure_or_the_bone_gets_the_same_patches_and_the_bone_still_blocks(exact, uncut):
    # the lighter model has no instance of what lies beneath its surface
    def without(m):
        m.instances = [i for i in m.instances if i.structure.id not in ("deep", "bone")]
        return m

    m, lattice = scene()
    found = patches.apply(without(m), "lite", [entry(["deep"], [("cover", 334)])], lattice, STRUCTURES)
    assert [(p["deep"], p["faces"]) for p in found] == [(["deep_r"], 64), (["deep_l"], 64)]
    m, lattice = scene()
    fill(lattice, ((-0.08, 0.03, -0.0025), (-0.06, 0.07, 0.0)), 5)
    found = patches.apply(without(m), "lite", [entry(["deep"], [("cover", 334)])], lattice, STRUCTURES)
    assert [p["faces"] for p in found] == [0, 0]


def test_a_body_carried_from_another_is_cut_as_that_one_is(exact):
    his, lattice = scene("muscles")
    hers, smaller = scene("muscles")[0], np.float32([0.8, 0.9, 1.1])
    hers.layers["muscles"].V *= smaller  # the same faces at other places; her own lattice is never asked
    entries, source = [entry(["deep"], [("cover", 334)])], copy.deepcopy(his)
    found = patches.apply(hers, "full", entries, like=(source, lattice))
    assert found == patches.apply(his, "full", entries, lattice) and found[0]["faces"] == 78
    a, b = his.layers["muscles"], hers.layers["muscles"]
    assert np.array_equal(a.F, b.F) and np.array_equal(a.cell, b.cell)
    assert b.V == pytest.approx(a.V * smaller, abs=1e-6)  # her new vertices as far along her edges
    assert np.array_equal(source.layers["muscles"].F, scene("muscles")[0].layers["muscles"].F)  # the source is not cut
    assert list(hers.outside) == list(his.outside) == ["muscles"] and not source.outside
    assert len(b.F) == len(hers.outside["muscles"]) and np.array_equal(hers.outside["muscles"], his.outside["muscles"])
    other = scene("muscles")[0]
    other.layers["muscles"].F = other.layers["muscles"].F[::-1].copy()
    with pytest.raises(ValueError, match="not the faces of the body it was carried from"):
        patches.apply(other, "full", entries, like=(source, lattice))


def test_the_full_model_counts_only_faces_on_the_outside_of_the_solid(exact):
    m, lattice = scene("muscles")
    fill(lattice, ((-0.13, -0.03, 0.02), (-0.01, 0.13, 0.025)), 2)  # 5 mm of other tissue over the slab
    entries = [entry(["deep"], [("cover", 334)])]
    assert [p["faces"] for p in patches.apply(m, "full", entries, lattice)] == [0, 0]
    m, lattice = scene("muscles")
    assert [p["faces"] for p in patches.apply(m, "full", entries, lattice)] == [78, 78]  # its border faces cut
    layer = m.layers["muscles"]
    for cell in (334, 335):  # 4 x 8 squares of 25 mm², the cut a little inside their border
        faces = layer.F[layer.cell[layer.F[:, 0]] == cell]
        V = layer.V[faces].astype(np.float64)
        area = 0.5 * np.linalg.norm(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), axis=1).sum()
        assert 0.9 * 32 * 25e-6 < area <= 32 * 25e-6 + 1e-9
        assert np.allclose(V[..., 2], 0.02)


def test_the_free_space_of_a_saved_lattice_is_kept_as_it_was_found(monkeypatch, tmp_path):
    _, lattice = scene()
    monkeypatch.setattr(patches, "BUILD", tmp_path)
    monkeypatch.setattr(patches, "build_of", lambda body: tmp_path)
    monkeypatch.setattr(patches.Lattice, "load", lambda: lattice)
    monkeypatch.setattr(patches.kept, "apart", lambda *_, **__: patches._store_exterior())
    assert np.array_equal(patches.exterior(), lattice.exterior()) and 0 < lattice.exterior().mean() < 1


def test_the_first_entry_wins_where_two_reach_the_same_face(exact, uncut):
    m, lattice = scene()
    fill(lattice, ((-0.08, 0.03, -0.04), (-0.06, 0.07, -0.02)), 4)
    found = patches.apply(m, "lite", [entry(["deeper"], [("cover", 334)], depth=45),
                                       entry(["deep"], [("cover", 336)], depth=45)], lattice)  # fmt: skip
    assert [(p["cell"], p["faces"]) for p in found] == [(334, 64), (335, 64), (336, 0), (337, 0)]


def test_a_pair_the_list_leaves_out_is_named_and_not_drawn():
    m, lattice = scene()
    entries = [entry(["deep"], [("other", 334)])]
    assert patches.unlisted(m, "lite", entries, lattice, min_faces=10) == [
        {"covering": "cover_r", "deep": ["deep_r"], "faces": 64},
        {"covering": "cover_l", "deep": ["deep_l"], "faces": 64},
    ]
    assert patches.unlisted(m, "lite", entries, lattice, min_faces=65) == []
    cells = m.layers["body"].cell.copy()
    assert [p["faces"] for p in patches.apply(m, "lite", entries, lattice)] == [0, 0]
    assert np.array_equal(m.layers["body"].cell, cells)


def test_an_entry_or_covering_of_another_variant_is_not_cut(exact, uncut):
    m, lattice = scene()
    assert patches.apply(m, "full", [entry(["deep"], [("cover", 334)], variants=["lite"])], lattice) == []
    e = patches.Entry(("deep",), 30, ("full", "lite"), (patches.Covering("cover", 334, ("lite",)),))
    assert patches.apply(m, "full", [e], lattice) == []
    assert [p["faces"] for p in patches.apply(m, "lite", [e], lattice)] == [64, 64]


def test_a_region_is_whole_and_smooth_without_specks_or_pinholes(uncut):
    m, lattice = scene()
    fill(lattice, ((-0.10, 0.02, -0.02), (-0.06, 0.08, 0.0)), 3)  # the deep box, 40 x 60 mm under the slab
    fill(lattice, ((-0.085, 0.045, -0.02), (-0.08, 0.05, 0.0)), 0)  # with a pinhole under one square
    fill(lattice, ((-0.03, 0.10, -0.02), (-0.025, 0.105, 0.0)), 3)  # and a speck under another, apart from it
    patches.apply(m, "lite", [entry(["deep"], [("cover", 334)])], lattice)
    layer = m.layers["body"]
    C = centres(layer, 334)
    assert pieces(layer, 334) == 1
    assert ((C[:, 0] > -0.105) & (C[:, 0] < -0.055) & (C[:, 1] > 0.015) & (C[:, 1] < 0.085)).all()  # no speck
    hole = (C[:, 0] > -0.085) & (C[:, 0] < -0.08) & (C[:, 1] > 0.045) & (C[:, 1] < 0.05)
    assert hole.sum() == 2  # the pinhole's square is filled
    assert 0.8 * 192 < len(C) < 192  # the 8 x 12 squares of two faces, their corners rounded off
    mirrored = centres(layer, 335).astype(np.float64) * [-1, 1, 1]
    assert sorted(map(tuple, mirrored.round(6).tolist())) == sorted(map(tuple, C.astype(np.float64).round(6).tolist()))


def test_where_the_regions_of_two_entries_meet_their_shared_cell_shows_both():
    m, lattice = scene()
    fill(lattice, ((-0.10, 0.02, -0.02), (-0.06, 0.08, 0.0)), 3)  # deep
    fill(lattice, ((-0.08, 0.02, -0.04), (-0.04, 0.08, -0.02)), 4)  # deeper, half under it
    both = patches.Entry(("deep", "deeper"), 45, ("full", "lite"),
                         (patches.Covering("cover", 338, ("full", "lite")),), (("deep",), ("deeper",)))  # fmt: skip
    entries = [entry(["deep"], [("cover", 334)], depth=45), entry(["deeper"], [("cover", 336)], depth=45), both]
    found = patches.apply(m, "lite", entries, lattice)
    assert [p["cell"] for p in found] == [334, 335, 336, 337, 338, 339]
    assert found[4]["deep"] == ["deep_r", "deeper_r"]
    layer = m.layers["body"]
    x = [centres(layer, cell)[:, 0] for cell in (334, 338, 336)]
    assert all(len(c) for c in x)
    assert x[0].max() < x[1].mean() < x[2].min()  # deep alone, both, deeper alone, from left to right
    assert abs(x[1].mean() + 0.07) < 0.005  # both: where the boxes overlap


# ---------------------------------------------------------------- the list


def test_the_shipped_list_is_valid_its_cells_in_their_layers_ranges_and_free():
    structures = catalog.load()
    entries = patches.load()
    layer = {s.id: s.layer for s in structures}
    used = {cell for s in structures for _, cell, _ in s.instances}
    cells = [c.cell + k for e in entries for c in e.covering for k in (0, 1)]
    assert len(cells) == len(set(cells)) and not set(cells) & used
    for e in entries:
        for c in e.covering:
            # right and left in the covering structure's range
            assert all(catalog.in_layer(cell, layer[c.structure]) for cell in (c.cell, c.cell + 1))
    assert entries[0].deep == ("iliacus", "psoas_major") and entries[0].depth_mm == 90


LIST = """
patches:
  - deep: [deep]
    depth_mm: 40
    variants: [full, lite]
    covering:
      - {{structure: cover, cell: {cell}}}
"""


@pytest.mark.parametrize(
    "cell, message",
    [(128, "already used by cover_r"), (129, "already used by cover_l"), (383, "outside its layer's range"),
     (10, "outside its layer's range")],
)  # fmt: skip
def test_a_patch_cell_must_be_free_and_both_sides_in_the_range(tmp_path, cell, message):
    path = tmp_path / "patches.yaml"
    path.write_text(LIST.format(cell=cell))
    with pytest.raises(ValueError, match=message):
        patches.load(path, STRUCTURES)


def test_a_shared_cell_joins_two_earlier_entries_and_takes_their_structures(tmp_path):
    path = tmp_path / "patches.yaml"
    deeper = "  - deep: [deeper]\n    depth_mm: 60\n    variants: [lite]\n    covering:\n"
    body = LIST.format(cell=334) + deeper + "      - {structure: cover, cell: 336}\n"
    path.write_text(body + "  - joins: [deep, deeper]\n    covering:\n      - {structure: cover, cell: 338}\n")
    joined = patches.load(path, STRUCTURES)[2]
    assert (joined.deep, joined.depth_mm, joined.variants) == (("deep", "deeper"), 60, ("lite",))
    assert joined.joins == (("deep",), ("deeper",))
    path.write_text(body + "  - joins: [deep, other]\n    covering:\n      - {structure: cover, cell: 338}\n")
    with pytest.raises(ValueError, match="name two earlier entries"):
        patches.load(path, STRUCTURES)


@pytest.mark.parametrize(
    "text, message",
    [("structure: bone", "no soft-tissue structure"), ("structure: deep", "among the deep ones"),
     ("variants: [lite, phone]", "among the entry's"), ("colour: red", "unknown keys")],
)  # fmt: skip
def test_a_covering_must_be_soft_tissue_not_deep_itself_and_well_formed(tmp_path, text, message):
    path = tmp_path / "patches.yaml"
    key = text.split(":")[0]
    body = LIST.format(cell=334)
    body = body.replace("structure: cover", text) if key == "structure" else body.replace("334}", f"334, {text}}}")
    path.write_text(body)
    with pytest.raises(ValueError, match=message):
        patches.load(path, STRUCTURES)


def test_two_coverings_cannot_share_a_cell(tmp_path):
    path = tmp_path / "patches.yaml"
    path.write_text(LIST.format(cell=334) + "      - {structure: other, cell: 335}\n")
    with pytest.raises(ValueError, match="already used by patch deep on cover"):
        patches.load(path, STRUCTURES)


# ---------------------------------------------------------------- the full model

built = pytest.mark.skipif(not (BUILD / "model.pkl").exists(), reason="build the model first")


def test_on_the_full_model_every_listed_pair_is_found_and_every_other_face_keeps_its_cell(release):
    m, before = release.full, release.rigged.layers
    entries, found = patches.load(), release.patches["full"]
    cell_of = {i.id: i.cell for i in m.instances}
    owner = {}
    for e in entries:
        for c in e.covering:
            owner[c.cell], owner[c.cell + 1] = cell_of[f"{c.structure}_r"], cell_of[f"{c.structure}_l"]
    for name, layer in m.layers.items():
        old = before[name]
        assert np.array_equal(layer.V[: len(old.V)], old.V)  # the cut adds vertices on edges, moves none
        assert area(layer) == pytest.approx(area(old), rel=1e-5)
        assert len(old.F) <= len(layer.F) < 1.04 * len(old.F)
        was, now = old.cell, layer.cell[: len(old.V)]
        moved = was != now
        assert all(owner[c] == w for c, w in zip(now[moved].tolist(), was[moved].tolist()))
    assert len(found) == 2 * sum(1 for e in entries for c in e.covering if "full" in c.variants)
    for right, left in zip(found[::2], found[1::2]):
        assert right["faces"] > 0 and left["faces"] == right["faces"], right  # the left mirrors the right


# ---------------------------------------------------------------- outlines (ADR 23)


def sloped(lattice, slope=0.4):
    """The deep structure under the slab beyond a line at `slope` across its tiles, so that the border of its region is
    a sloped line, which mesh edges can only follow in steps."""
    lattice.label[:] = 0
    fill(lattice, COVER, 1)
    g = lattice.grid
    p = (np.indices(lattice.label.shape).transpose(1, 2, 3, 0) + np.array(g.lo) + 0.5) * g.h
    lattice.label[(p[..., 2] > -0.02) & (p[..., 2] < 0) & (p[..., 1] - 0.05 > slope * (p[..., 0] + 0.07))] = 3


def inner(found):
    """Strays of the outline away from the slab's edges, where only the sloped line runs."""
    stray, at = (np.concatenate([v[i] for v in found.values()]) for i in (0, 1))
    pick = (np.abs(at[:, 0]) > 0.03) & (np.abs(at[:, 0]) < 0.11) & (at[:, 1] > 0) & (at[:, 1] < 0.1)
    return stray[pick]


def test_on_both_models_the_border_is_cut_across_the_faces_as_a_smooth_line():
    entries = [entry(["deep"], [("cover", 334)])]
    strays = {}
    for variant in ("lite", "full"):
        m, lattice = scene("muscles")
        sloped(lattice)
        before = m.layers["muscles"]
        patches.apply(m, variant, entries, lattice)
        after = m.layers["muscles"]
        assert area(after) == pytest.approx(area(before), rel=1e-6) and np.array_equal(
            after.V[: len(before.V)], before.V
        )
        assert len(after.F) > len(before.F)
        right, left = after.cell == 334, after.cell == 335  # the left side is the mirror image of the right
        assert np.allclose(after.V[left] * [-1, 1, 1], after.V[right]) and np.allclose(
            after.weights[left], after.weights[right]
        )
        strays[variant] = inner(regions.outlines(m, variant, lattice, entries))
    assert strays["lite"].max() < 1.5e-3 and strays["full"].max() < 1.5e-3  # a line, not the steps of the 5 mm tiles


def test_on_the_lighter_model_the_border_between_a_muscle_and_its_aponeurosis_is_a_smooth_line_too(monkeypatch):
    monkeypatch.setattr(patches, "ONE_SHEET", (("cover", "other"),))
    entries, strays = [entry(["deep"], [("cover", 334), ("other", 336)])], {}
    for variant in ("lite", "full"):
        m, lattice = scene("muscles")
        fill(lattice, DEEP, 0)  # no patch at all
        layer = m.layers["muscles"]
        C, cell = layer.V[layer.F].mean(1), layer.cell[layer.F[:, 0]].astype(int)
        beyond = np.isin(cell, (CELL["cover"], CELL["cover"] + 1)) & (C[:, 1] - 0.05 > 0.4 * (0.07 - np.abs(C[:, 0])))
        cell[beyond] += CELL["other"] - CELL["cover"]
        m.layers["muscles"] = patches.cut(layer, cell)  # along the edges of the tiles, in steps
        patches.apply(m, variant, entries, lattice)
        after = m.layers["muscles"]
        V, F = after.V.astype(np.float64), after.F.astype(np.int64)
        cell = after.cell[F[:, 0]].astype(int)
        U, welded = patches._weld(V, F)
        edges, (a, b) = patches._adjacent(welded)
        P = U[np.unique(edges[(cell[a] == CELL["cover"]) & (cell[b] == CELL["other"])
                              | (cell[a] == CELL["other"]) & (cell[b] == CELL["cover"])])]  # fmt: skip
        P = P[(P[:, 0] > -0.11) & (P[:, 0] < -0.03) & (P[:, 2] > 0.015)]
        strays[variant] = np.abs(P[:, 1] - 0.05 - 0.4 * (P[:, 0] + 0.07)).max() / np.hypot(1, 0.4)
        assert np.allclose(after.UV[:, 0], (after.cell + 0.5) / catalog.PALETTE_CELLS)
        for c in (CELL["cover"], CELL["other"]):
            assert np.allclose(after.V[after.cell == c + 1] * [-1, 1, 1], after.V[after.cell == c])
    assert strays["lite"] < 1.5e-3 < strays["full"]  # which has two meshes there, each with its own border


def test_a_region_that_the_cut_would_take_below_the_least_area_stays(monkeypatch):
    entries = [entry(["deep"], [("cover", 334)], variants=("full",))]

    def drawn(least, whole=patches._whole):
        m, lattice = scene("muscles")
        monkeypatch.setitem(patches.MIN_AREA, "full", least)
        monkeypatch.setattr(patches, "_whole", whole)
        patches.apply(m, "full", entries, lattice)
        layer = m.layers["muscles"]
        return [meshops.area(layer.V, layer.F[layer.cell[layer.F[:, 0]] == cell]) for cell in (334, 335)]

    whole = patches._whole
    region = drawn(1e-6, lambda layer, cell, *_: (layer, cell, None))[0]  # before the cut, along the tiles
    left = drawn(1e-6)[0]
    assert left < 0.95 * region  # the cut takes some of it
    least = (left + region) / 2
    assert drawn(least, patches._along) == [0, 0]
    right, mirrored = drawn(least, whole)
    assert right >= least and mirrored == pytest.approx(right)


def test_a_patch_that_is_covered_or_not_drawn_fails_the_check(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from pipeline.checks import surface

    entries = [entry(["deep"], [("cover", 334)], variants=("full",))]
    m, lattice = scene("muscles")
    found = [p for p in patches.apply(m, "full", entries, lattice) if p["faces"]]
    (tmp_path / "verify").mkdir()
    (tmp_path / "verify" / "shots.json").write_text('{"shots": [], "lite": []}')
    monkeypatch.setattr(surface, "BUILD", tmp_path)
    monkeypatch.setattr(patches, "load", lambda: entries)
    monkeypatch.setattr(patches, "unlisted", lambda *_, **__: [])

    def check(m, listed):
        monkeypatch.setattr(surface, "_metadata", lambda: {"patches": listed, "structures": []})
        faces = sum(len(layer.F) for layer in m.layers.values())
        return surface.check_seen(SimpleNamespace(model=lambda _: m), "full", None, lattice, np.zeros(faces, bool))

    ok, detail = check(m, found)
    assert ok and detail.startswith("2 of 2 listed patches seen"), detail
    ok, detail = check(m, [])
    assert not ok and detail.startswith("not drawn: cover over deep; "), detail
    V, F = tiled_box((-0.2, -0.1, -0.1), (0.2, 0.2, 0.1), tile=0.1)  # round all of it
    layer, n = m.layers["muscles"], len(V)
    arrays = [V, V, np.zeros((n, 2)), np.zeros((n, 4)), np.tile([1.0, 0, 0, 0], (n, 1)), F, np.full(n, CELL["other"]),
              np.ones(n)]  # fmt: skip
    kinds = (getattr(layer, f.name).dtype for f in dataclasses.fields(layer) if f.name != "name")
    m.layers["shell"] = model.Layer("shell", *(a.astype(kind) for a, kind in zip(arrays, kinds)))
    ok, detail = check(m, found)
    assert not ok and detail.startswith("never seen: cover_r over deep_r, cover_l over deep_l; "), detail


def test_outlines_along_the_edges_of_the_triangles_fail_the_check_and_cut_ones_pass(monkeypatch):
    from pipeline.checks import colour

    entries = [entry(["deep"], [("cover", 334)], depth=90)]
    monkeypatch.setattr(regions, "load_patches", lambda: entries)

    def check(size=3):  # tiles of 15 mm
        m, lattice = scene("muscles")
        sloped(lattice)
        m.layers["muscles"].V[:] *= size
        lattice.grid = voxel.Grid(lattice.grid.lo, lattice.grid.shape, H * size)
        patches.apply(m, "lite", entries, lattice)
        return colour.check_outlines(m, "lite", lattice)

    ok, detail = check()
    assert ok, detail
    monkeypatch.setattr(patches, "_along", lambda layer, cell, *_, **__: (layer, cell, None))
    ok, detail = check()
    assert not ok, detail


def test_a_straight_outline_does_not_stray_steps_and_spikes_do():
    t = np.linspace(0, 0.1, 21)
    line = np.c_[t, 0.3 * t, 0 * t]
    assert regions._stray(line, False)[1].max() < 1e-9
    steps = np.c_[t, 0.004 * (np.arange(21) % 2), 0 * t]  # zigzag over triangles 1 cm wide, 4 mm high
    assert regions._stray(steps, False)[1].max() > 0.002
    spike = np.r_[np.c_[np.linspace(0, 0.05, 6), np.zeros((6, 2))], [[0.051, 0.015, 0]],
                  np.c_[np.linspace(0.052, 0.1, 6), np.zeros((6, 2))]]  # fmt: skip
    assert regions._stray(spike, False)[1].max() > 0.004
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    samples, stray = regions._stray(0.05 * np.c_[np.cos(a), np.sin(a), 0 * a], True)
    assert stray.max() < regions.STRAY**2 / (2 * 0.05) + 3e-4 and len(samples) == pytest.approx(314, abs=2)


def test_outlines_split_into_paths_where_three_cells_meet():
    # a Y: three arms from vertex 0, and a separate loop
    edges = np.array([[0, 1], [1, 2], [0, 3], [3, 4], [0, 5], [10, 11], [11, 12], [12, 10]])
    found = regions._paths(edges)
    open_ = sorted((p, ends) for p, closed, ends in found if not closed)
    assert open_ == [([0, 1, 2], (True, False)), ([0, 3, 4], (True, False)), ([0, 5], (True, False))]
    assert [sorted(p) for p, closed, _ in found if closed] == [[10, 11, 12]]


@built
@pytest.mark.parametrize("variant,stored", [("full", "model.pkl"), ("lite", "lite.pkl")])
def test_the_outlines_along_the_edges_are_stepped(variant, stored):
    from pipeline import verify

    lattice = patches.Lattice.load()
    edges = pickle.loads((BUILD / stored).read_bytes())
    cut, patches._along = patches._along, lambda layer, cell, *_, **__: (layer, cell, None)  # as before the cut
    try:
        patches.apply(edges, variant, lattice=lattice)
    finally:
        patches._along = cut
    assert not verify.check_outlines(edges, variant, lattice)[0]
