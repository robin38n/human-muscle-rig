"""The sheets of muscle laid between bones and skin (sheets.py): on a ball of bone under a ball of skin, as
catalog/sheets.yaml asks for them, and as they are built."""

import inspect
import re
from itertools import combinations
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from pipeline import bp3d, catalog, geometry, meshops, sheets, voxel
from pipeline.paths import CATALOG, build_of

from .shapes import box, needs_source, sphere, with_blender

SPEC = sheets.load()
NAMES = [s.get("part", s["structure"]) for s in SPEC["sheets"]]
LAID = [s for s in catalog.load() if s.generate == "sheet"]


# ------------------------------------------------------------------------------- nets, thickness and depth


def test_a_net_goes_through_its_fibres_in_even_steps():
    fibres = [[(0, 0, 0), (0, 40, 0)], [(10, 0, 5), (10, 40, 5)], [(20, 0, 0), (20, 40, 0)]]
    P = sheets.net(fibres, 5, 9)
    assert P.shape == (5, 9, 3) and np.allclose(P[[0, 2, 4]][:, [0, -1]], np.array(fibres))
    steps = np.linalg.norm(np.diff(P, axis=1), axis=2)
    assert np.allclose(steps, 5)
    assert np.ptp(np.linalg.norm(np.diff(P, axis=0), axis=2)) < 0.1


def test_the_net_of_a_ring_closes():
    way = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    P = sheets.net([[(r * np.cos(a), r * np.sin(a), 0) for r in (10, 20)] for a in way], 32, 5, ring=True)
    assert np.allclose(np.linalg.norm(P[:, 0], axis=1), 10, atol=0.05)
    round_ = np.linalg.norm(np.diff(np.concatenate([P, P[:1]]), axis=0), axis=2)
    assert np.allclose(round_, round_[0], rtol=0.02)


def test_only_the_outer_fibres_are_drawn_back():
    P = sheets.net([[(0, 0, 0), (0, 0.04, 0)], [(0.02, 0, 0), (0.02, 0.04, 0)]], 9, 11)
    out = sheets.rounded(P, (0.002, 0.005))
    assert np.allclose(out[4], P[4])
    assert np.allclose(out[[0, -1], 0, 1], 0.002) and np.allclose(out[[0, -1], -1, 1], 0.035)
    assert (np.diff(out[:5, 0, 1]) < 0).all()


def test_a_sheet_is_as_thick_as_given_and_thin_at_its_borders():
    th = sheets.thickness({"thickness": [1, 4, 2]}, 9, 11) * 1000
    assert np.allclose(th[4], np.interp(np.linspace(0, 1, 11), [0, 0.5, 1], [1, 4, 2]))
    assert np.allclose(th[[0, -1]], sheets.RIM * 1000) and th.min() == sheets.RIM * 1000
    each = sheets.thickness({"thickness": [[1, 1], [3, 3], [2, 2]], "edge": 100}, 9, 11) * 1000
    assert np.allclose(each[4], 3) and np.allclose(each[2], 2, atol=0.01)
    ring = sheets.thickness({"thickness": [2]}, 12, 9, ring=True) * 1000
    assert np.allclose(ring[:, 4], 2) and np.allclose(ring[:, [0, -1]], sheets.RIM * 1000)


def test_a_sheet_settles_between_its_bounds_and_bends_no_more_than_it_has_to():
    s = np.linspace(0, 1, 21)
    slope = np.add.outer(0.2 * s[:11], 0.3 * s)
    free = np.full(slope.shape, 10.0)
    assert np.allclose(sheets.settle(slope, np.full(slope.shape, 0.02), -free, free), slope)
    bump = slope + 0.5 * (np.abs(np.subtract.outer(s[:11], s) - 0.1) < 0.03)
    smooth = sheets.settle(bump, np.full(slope.shape, 0.02), -free, free)
    assert np.abs(np.diff(smooth, 2, axis=1)).max() < 0.1 * np.abs(np.diff(bump, 2, axis=1)).max()
    low, high = slope + 0.1, slope + 0.2
    held = sheets.settle(bump, np.full(slope.shape, 0.02), low, high)
    assert (held >= low).all() and (held <= high).all()
    low[5, 10] = high[5, 10] + 1  # no room: what lies beneath counts
    assert sheets.settle(bump, np.full(slope.shape, 0.02), low, high)[5, 10] == low[5, 10]


def test_two_faces_become_one_closed_sheet():
    inner = np.stack(np.meshgrid(np.linspace(0, 0.02, 5), np.linspace(0, 0.04, 9), [0.0], indexing="ij"), -1)[:, :, 0]
    V, F = sheets.shell(inner, inner + [0, 0, 0.002])
    assert meshops.edge_stats(F) == (0, 0) and meshops.volume(V, F) == pytest.approx(0.02 * 0.04 * 0.002)
    turn = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    inner = np.stack([np.stack([r * np.cos(turn), r * np.sin(turn), 0 * turn], -1) for r in (0.01, 0.015, 0.02)], 1)
    V, F = sheets.shell(inner, inner + [0, 0, 0.002], ring=True)
    assert meshops.edge_stats(F) == (0, 0) and len(V) - len(F) // 2 == 0  # a hole through it
    assert meshops.volume(V, F) == pytest.approx(np.pi * (0.02**2 - 0.01**2) * 0.002, rel=0.01)


# ------------------------------------------------------------------------------- laid on a made-up body

BONE, SKIN = 0.030, 0.040  # radii of a ball of bone under a ball of skin
PATCH = [[[-18, y, None] for y in (-10, 0, 10)], [[-4, y, None] for y in (-10, 0, 10)]]
SHEET = {"net": [9, 13], "fibres": PATCH, "thickness": [2.0], "depth": [0], "cover": [3]}


def _region(skin=None, **bones):
    """The right half of a body that is a ball, by default with nothing but a ball of bone in it."""
    meshes = {"FJ2810": skin or sphere(SKIN, 48, 96), "ball": sphere(BONE, 48, 96), **bones}
    part = lambda sid: SimpleNamespace(element=sid, name=sid)  # noqa: E731
    structures = [SimpleNamespace(id=sid, parts=[part(sid)], paired=sid != "ball", under_skin_mm=0) for sid in meshes]
    with patch.object(sheets.bp3d, "load", lambda element, name: meshes[element]):
        deep = [sid for sid in meshes if sid != "FJ2810"]
        return sheets.Region(structures, {"box": [[-50, -50, -50], [0, 50, 50]], "open": [], "deep": deep})


def _mirrored(V):
    """Whether points are their own mirror image, to a hundredth of a millimetre."""
    P = np.round(V, 5) + 0.0
    return {tuple(p) for p in P} == {tuple(p) for p in P * [-1, 1, 1] + 0.0}


def _faces(mesh):
    """Distances from the middle of the body to the points of the outer and of the inner face, millimetres."""
    return np.linalg.norm(mesh[0], axis=1).reshape(2, *SHEET["net"]) * 1000


@with_blender
def test_a_sheet_lies_on_the_bone_as_thick_as_asked():
    (V, F), size = _region().lay("sheet", SHEET)
    assert meshops.edge_stats(F) == (0, 0) and meshops.volume(V, F) > 0
    outer, inner = _faces((V, F))
    assert 30.15 < inner.min() and inner.max() < 30.6  # it bridges what of the bone's curve its fibres do not follow
    assert np.allclose((outer - inner)[4], 2, atol=0.02) and size["thickness"] == pytest.approx(2)
    assert 15.5 < size["length"] < 20.5 and size["width"][1] == pytest.approx(15, abs=1)  # its corners are rounded


@with_blender
def test_a_sheet_leaves_room_for_the_fat_and_thins_for_it():
    outer, _ = _faces(_region().lay("under the fat", SHEET | {"depth": [1]})[0])
    assert np.allclose(outer[4], SKIN * 1000 - 3, atol=0.15)
    tight = SHEET | {"cover": [9]}  # of the 10 mm between bone and skin
    for more, thick in (({}, sheets.LEAST * 2), ({"least": 0.3}, 0.8)):
        outer, inner = _faces(_region().lay("tight", tight | more)[0])
        assert np.allclose((outer - inner)[4], thick, atol=0.1), more


@with_blender
def test_a_sheet_lies_on_the_one_before_unless_it_runs_through_it():
    region = _region()
    below = _faces(region.lay("first", SHEET)[0])[0]
    over, through = (_faces(region.lay("next", SHEET | more)[0])[1] for more in ({}, {"beside": ["first", "next"]}))
    assert (over[2:-2] > below[2:-2]).all() and np.allclose(over[4], below[4] + sheets.GAP * 1000, atol=0.15)
    assert 30.15 < through.min() and through.max() < 30.6


@with_blender
def test_a_sheet_passes_under_an_arch_of_bone():
    arch = box((-0.018, -0.003, 0.033), (-0.004, 0.003, 0.035))
    beneath = [[[x, -10, None], [x, 0, np.sqrt(30**2 - x**2)], [x, 10, None]] for x in (-18, -4)]
    spec = SHEET | {"fibres": beneath, "cover": [0.5]}
    grid = voxel.Grid.around((-0.03, -0.02, 0.01), (0, 0.02, 0.04), 0.0005)
    V, F = _region(arch=arch).lay("sheet", spec | {"under_bone": True})[0]
    assert not (voxel.voxelize(V, F, grid) & voxel.voxelize(*arch, grid)).any()
    middle = lambda V: V[(np.abs(V[:, 1]) < 0.002) & (V[:, 0] < -0.006) & (V[:, 0] > -0.016)][:, 2]  # noqa: E731
    assert middle(V).max() < 0.033 and np.allclose(np.ptp(_faces((V, F)), axis=0)[4], 2, atol=0.02)
    assert middle(_region(arch=arch).lay("sheet", spec)[0][0]).min() > 0.035  # without: over it


@with_blender
def test_a_sheet_with_a_way_of_its_own_is_as_thick_as_asked_square_to_itself():
    straight, slanted = (
        _region().lay("sheet", SHEET | {"way": way, "depth": [None], "thickness": [4.0], "cover": [0.5]})[0]
        for way in ([-0.36, 0, 0.93], [-0.36, 0.64, 0.68])
    )
    for V, F in (straight, slanted):
        assert meshops.edge_stats(F) == (0, 0)
        outer, inner = V.reshape(2, *SHEET["net"], 3)
        along, across = (np.gradient((outer + inner) / 2, axis=a)[4, 6] for a in (1, 0))
        square = np.cross(across, along) / np.linalg.norm(np.cross(across, along))
        assert abs((outer - inner)[4, 6] @ square) == pytest.approx(0.004, abs=0.0005)


@with_blender
def test_a_sheet_on_the_midline_is_its_own_mirror_image():
    across = [[[x, y, None] for y in (-10, 0, 10)] for x in (-9, 0, 9)]
    V, F = _region().lay("sheet", SHEET | {"fibres": across, "midline": True})[0]
    assert meshops.edge_stats(F)[0] == 0
    assert _mirrored(V)
    paired = _region().lay("sheet", SHEET | {"fibres": across})[0][0]
    assert paired[:, 0].max() < 0  # one of two never touches its twin


@with_blender
def test_a_point_without_one_coordinate_lies_on_the_bone_or_the_skin():
    region = _region()
    for point, radius in (([-10, 5, None], BONE), ([None, 5, 10], BONE), ([-10, 5, None, "skin"], SKIN)):
        found = region.find(point)
        assert np.linalg.norm(found) == pytest.approx(radius, abs=0.0005)
        assert all(v is None or found[k] == pytest.approx(v / 1000) for k, v in enumerate(point[:3]))
    assert np.allclose(region.find([-10, 5, 12]), [-0.010, 0.005, 0.012])
    past = region.find([-5, 36, None])  # beside the bone: the point of it nearest to the line
    assert np.allclose(past, np.array([-5, 36, 0]) / np.hypot(5, 36) * BONE, atol=0.001)


@with_blender
def test_what_reaches_the_skin_is_drawn_in_under_it():
    region, way = _region(), np.array([-0.6, 0.0, 0.8])
    depth = np.array([-1.0, 0.0, 1.0, 3.0, 5.0, 7.0, 9.0]) / 1000  # one lies outside
    drawn = np.linalg.norm(region.under((SKIN - depth)[:, None] * way, 0.002), axis=1)
    assert drawn.max() == pytest.approx(SKIN - 0.002, abs=0.0002)
    assert (np.diff(drawn) < 0).all() and np.allclose(drawn[-2:], (SKIN - depth)[-2:])


@with_blender
def test_a_skin_with_a_hole_is_refused():
    V, F = sphere(SKIN, 48, 96)
    with pytest.raises(RuntimeError, match="does not close"):
        _region(skin=(V, F[V[F].mean(axis=1)[:, 2] < 0.02]))


# ------------------------------------------------------------------------------- as the catalogue asks for them


def test_the_catalogue_and_the_file_name_the_same_structures():
    assert {s["structure"] for s in SPEC["sheets"]} == {s.id for s in LAID}
    with pytest.raises(ValueError, match="masseter"):
        sheets.lay([s for s in catalog.load() if s.id != "masseter"])


def test_every_name_in_the_file_stands_for_something():
    known = {s.id for s in catalog.load()}
    assert len(set(NAMES)) == len(NAMES)
    for spec in SPEC["regions"].values():
        assert known >= set(spec["deep"])
    for k, (name, spec) in enumerate(zip(NAMES, SPEC["sheets"])):
        lies_there = {*SPEC["regions"][spec["region"]]["deep"], *NAMES[:k]}
        assert lies_there >= set(spec.get("beside", ())), name  # another name would be passed over


def test_every_key_of_a_sheet_is_read():
    read = set(re.findall(r'\b(?:spec|sheet)(?:\.get\(|\[)"(\w+)"', inspect.getsource(sheets)))
    for name, spec in zip(NAMES, SPEC["sheets"]):
        assert read >= spec.keys(), name  # one with a typing mistake would be passed over


def test_every_sheet_is_described_in_full():
    for name, spec in zip(NAMES, SPEC["sheets"]):
        lo, hi = np.array(SPEC["regions"][spec["region"]]["box"], float)
        points = [p for fibre in spec["fibres"] for p in fibre]
        for p in points:
            assert p[:3].count(None) <= 1 and p[3:] in ([], ["skin"]), (name, p)
            at = [v if k or v is None or not spec.get("midline") else -abs(v) for k, v in enumerate(p[:3])]
            assert all(v is None or lo[k] <= v <= hi[k] for k, v in enumerate(at)), (name, p)
        assert len(spec["fibres"]) >= (4 if spec.get("ring") else 2) and min(map(len, spec["fibres"])) >= 2, name
        rows = spec["thickness"] if np.ndim(spec["thickness"][0]) else [spec["thickness"]]
        assert len(rows) in (1, len(spec["fibres"])) and 0.3 < min(map(min, rows)) and max(map(max, rows)) < 20, name
        assert all(v is None or 0 <= v <= 1 for v in spec["depth"]) and min(spec["cover"]) >= 0, name


# ------------------------------------------------------------------------------- as they are built

built = pytest.mark.skipif(not (build_of("male") / "meshes.npz").exists(), reason="build the geometry first")


def _built():
    meshes = geometry.load_meshes(build_of("male"))
    return {s.id: meshes[s.id][0][1:] for s in LAID}


@built
def test_the_sheets_are_built_closed_each_on_its_side():
    for s, (V, F) in zip(LAID, _built().values()):
        assert meshops.volume(V, F) > 0, s.id
        if not s.parts:  # what the source has of the interossei is not closed everywhere
            assert meshops.edge_stats(F)[0] == 0, s.id
        assert V[:, 0].max() < 0 if s.paired else _mirrored(V), s.id


@built
def test_every_sheet_is_as_thick_as_asked_or_as_its_least_allows():
    meshes, first = _built(), {}
    for name, spec in zip(NAMES, SPEC["sheets"]):
        sid, net = spec["structure"], spec["net"]
        if spec.get("midline"):  # its points are no longer those of the net
            continue
        V, own = meshes[sid][0], [2 * np.prod(s["net"]) for s in SPEC["sheets"] if s["structure"] == sid]
        start = first.get(sid, len(V) - sum(own))  # after what the source has of the structure
        first[sid] = start + 2 * np.prod(net)
        outer, inner = V[start : first[sid]].reshape(2, *net, 3)
        thick, asked = np.linalg.norm(outer - inner, axis=2), sheets.thickness(spec, *net, spec.get("ring", False))
        least = np.maximum(spec.get("least", sheets.LEAST) * asked, sheets.RIM)
        free = np.maximum(outer[..., 0], inner[..., 0]) < -0.0004  # not cut off before the midline
        most = asked * (2 if "way" in spec else 1)  # at a slant to its way it is longer along it than thick
        assert ((least - 1e-5 < thick) & (thick < most + 1e-5))[free].all(), name


@built
def test_the_chewing_muscles_have_the_volumes_the_file_tells():
    text = " ".join((CATALOG / "sheets.yaml").read_text(encoding="utf-8").replace("#", " ").split())
    told = re.search(r"(\d+) cm³ of masseter and (\d+) cm³ of temporalis", text).groups()
    told += re.search(r"(\d+) cm³ of medial and (\d+) cm³ of lateral pterygoid", text).groups()
    for sid, volume in zip(("masseter", "temporalis", "medial_pterygoid", "lateral_pterygoid"), told):
        assert meshops.volume(*_built()[sid]) * 1e6 == pytest.approx(float(volume), rel=0.05), sid


@built
def test_the_sheets_do_not_run_through_each_other():
    part_of = dict(zip(NAMES, (s["structure"] for s in SPEC["sheets"])))
    beside = {frozenset((s["structure"], part_of.get(b, b))) for s in SPEC["sheets"] for b in s.get("beside", ())}
    filled = {}
    for sid, (V, F) in _built().items():
        g = voxel.Grid.around(V.min(axis=0), [min(V[:, 0].max(), 0), *V[:, 1:].max(axis=0)], 0.0005, pad=1)
        filled[sid] = g, voxel.voxelize(V, F, g)
    for one, two in combinations(filled, 2):
        (a, in_a), (b, in_b) = filled[one], filled[two]
        shared = (in_a & voxel.crop(in_b, b, a)).sum() / min(in_a.sum(), in_b.sum())
        assert shared < 0.025 or frozenset((one, two)) in beside, (one, two, shared)


@built
@needs_source
def test_the_sheets_keep_out_of_the_bones():
    # share of a sheet's volume within the source's bones; more where it fills the space between two of them
    limits = {"lateral_pterygoid": 0.015, "interossei_foot": 0.02, "depressor_septi_nasi": 0.04}  # of the last 3 mm3
    by_id, bones = {s.id: s for s in catalog.load()}, []
    for sid in ("skull", "mandible", "upper_teeth", "lower_teeth", "foot_bones", "tibia", "fibula"):
        for part in by_id[sid].parts:
            mesh = bp3d.load(part.element, part.name)
            bones.append(mesh if by_id[sid].paired else meshops.symmetrize_x(*mesh))
    for sid, (V, F) in _built().items():
        g = voxel.Grid.around(V.min(axis=0), V.max(axis=0), 0.0005, pad=2)
        sheet, bone = voxel.voxelize(V, F, g), np.zeros(g.shape, bool)
        for BV, BF in bones:
            if (BV.min(axis=0) < V.max(axis=0)).all() and (BV.max(axis=0) > V.min(axis=0)).all():
                bone |= voxel.voxelize(BV, BF, g)
        share = (sheet & bone).sum() / sheet.sum()
        assert share < limits.get(sid, 0.01), (sid, share)
