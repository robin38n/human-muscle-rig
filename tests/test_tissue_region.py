import types

import numpy as np
import pytest

from pipeline import meshops
from pipeline.tissue import anatomy, cage, cells, equilibrium, fibres, region, sheet, touch

from .test_tissue_equilibrium import box

LONG, HALF = 0.16, 0.005
BENT = ((0.0,), "reference"), ((90.0,), "reference")


@pytest.fixture(scope="module")
def bar():
    return _bar()


def _bar(thick=0.0):
    V, F = box([-HALF, 0.0, -HALF], [HALF, LONG, HALF], (2, 24, 2))
    V = V * (1 + thick * np.sin(np.pi * V[:, 1:2] / LONG) * [1, 0, 1])
    V = V + 0.0004 * np.sin(np.pi * V[:, 1:2] / LONG) * [1, 0, 0]
    own = cage.around(V, F, 0.005)
    low, high = V[:, 1] < 0.001, V[:, 1] > LONG - 0.001
    ends = [np.unique(own.nodes[on]) for on in (low, high)]
    way = fibres.of(own, ends[0], np.setdiff1d(ends[1], ends[0]), tendon=0.0)
    bound = np.where(low, 0, np.where(high, 1, -1))
    body = cells.Cells(own.X, own.corners, own.filled, *region._material(own, way))
    far = box([0.5, 0.0, 0.0], [0.51, 0.01, 0.01], (1, 1, 1))
    bones = [equilibrium.Bone("low", *far), equilibrium.Bone("high", far[0] + [0.1, 0, 0], far[1])]
    soft = equilibrium.Soft("bar", V, F, body, own.nodes, own.share, own.cell, np.full(len(own.X), -1), bound)
    system = equilibrium.System([soft], bones, region.MU, region.REACH)
    evens, tones = {"bar": fibres.Even(own, way)}, {"bar": region._Tone(way, own)}
    made = region.Region(system, ["bar"], ["low", "high"], None, {"bar": own}, {"bar": way}, evens=evens, tones=tones,
                         held={"bar": ([([0], 1.0)], [([1], 1.0)])}, gives={"bar": np.ones(len(own.corners))},
                         active=["bar"])  # fmt: skip

    def matrices(angles):
        T, a = np.tile(np.eye(4), (2, 1, 1)), np.radians(angles[0])
        T[1, :2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        return T

    made.matrices = matrices
    return made


def _come_together(share):
    def path(s):
        T = np.tile(np.eye(4), (2, 1, 1))
        T[1, 1, 3] = -share * s * LONG
        return T

    return path


def test_flesh_whose_ends_come_together_stays_straight_under_the_reference_load(bar):
    system, bowed, path = bar.system, {}, _come_together(0.15)
    for load in (None, region.Taut(bar, bar.none(), *BENT)):
        system.begin()
        bar.hold(bar.none())
        s, x, last = list(system.follow(path, system.X, step=0.1, load=load))[-1]
        assert s == 1.0 and last.settled, last.why
        middle = np.abs(system.rest[: system.soft_points, 1] - LONG / 2) < 0.006
        bowed[load is None] = system.points(x, path(1.0))[: system.soft_points][middle, 0].mean()
    assert bowed[False] < 0.2 * bowed[True] and bowed[True] > 0.008
    flesh = load.r[bar.cages["bar"].kept]
    assert np.median(flesh) == pytest.approx(0.85 * (1 - region.TONE), abs=0.01)
    pull = system.reactions(x, path(1.0))
    assert pull["low"][0][1] > 0 > pull["high"][0][1]


def test_flesh_that_is_longer_than_at_rest_does_nothing_by_itself(bar):
    system, load = bar.system, region.Taut(bar, bar.none(), *BENT)
    system.begin()
    bar.hold(bar.none())
    *_, (_, x, last) = system.follow(_come_together(-0.25), system.X, step=0.25, load=load)
    assert last.settled and (load.r > 0.995).all()
    assert load(system.X, 0.0, 1e-3) is None
    assert load(system.X, 0.1, 1e-3) is not None and load.r.min() > 1 - region.TONE


def test_an_activation_shortens_the_muscles_it_is_asked_of_whatever_length_they_have(bar):
    system, pull, still = bar.system, {}, lambda s: np.tile(np.eye(4), (2, 1, 1))
    flesh = bar.cages["bar"].kept & bar.fibres["bar"].clear
    for share in (0.0, 0.5, 1.0):
        load = region.Taut(bar, bar.none(), ((0.0,), "reference"), ((0.0,), share))
        system.begin()
        bar.hold(bar.none())
        *_, (_, x, last) = system.follow(still, system.X, step=0.25, load=load)
        assert last.settled and np.allclose(load.r[flesh], 1 - share * (1 - region.FULL))
        pull[share] = system.reactions(x, still(1.0))["low"][0][1]
    assert abs(pull[0.0]) < 1e-3 * pull[1.0] and 0.3 < pull[0.5] / pull[1.0] < 0.6
    bar.active = []
    assert not region.Taut(bar, bar.none(), ((0.0,), "reference"), ((0.0,), 1.0)).told
    bar.active = ["bar"]


def test_a_muscle_wakes_as_the_bones_at_its_ends_turn_against_each_other(bar):
    turned = [bar.reference(bar.system.X, [a]) for a in (0.0, 10.0, 30.0, 170.0)]
    flesh = bar.cages["bar"].kept & bar.fibres["bar"].clear
    least = [r[flesh].min() for r in turned]
    assert least[0] == 1 and 1 - region.TONE < least[1] < 1
    assert least[2] == least[3] and np.median(turned[2][flesh]) == pytest.approx(1 - region.TONE, abs=1e-3)


def test_the_tone_of_a_muscle_does_not_draw_its_thin_ends_into_its_belly():
    own, still, went = _bar(thick=1.0), lambda s: np.tile(np.eye(4), (2, 1, 1)), []
    tone = own.tones["bar"]
    for held in (lambda share: np.full(tone.steep.shape, region.TONE * float(np.max(share))), tone):
        own.tones["bar"] = held
        own.system.begin()
        own.hold(own.none())
        load = region.Taut(own, own.none(), *BENT)
        *_, (_, x, last) = own.system.follow(still, own.system.X, step=0.5, load=load)
        assert last.settled
        V = own.system.rest[: own.system.soft_points]
        quarter = np.abs(V[:, 1] - LONG / 4) < 0.008
        went.append((own.system.points(x, still(1.0)) - own.system.rest)[: len(V)][quarter, 1].mean())
    assert went[0] > 0.0003 and abs(went[1]) < 0.5 * went[0], went


def test_a_tendon_that_a_muscle_joins_all_along_has_its_fibres_along_it():
    V, F = box([-HALF, 0.0, -HALF], [HALF, LONG, HALF], (2, 24, 2))
    own = cage.around(V, F, 0.005)
    joined, heel = np.flatnonzero((V[:, 0] > HALF - 1e-6) & (V[:, 1] > 0.01)), np.flatnonzero(V[:, 1] < 0.001)
    way = fibres.of(own, np.unique(own.nodes[joined]), np.unique(own.nodes[heel]), tendon=1.0)
    assert way.clear[own.kept].all()
    assert (own.filled * -way.direction[..., 1]).sum() / own.filled.sum() > 0.95


def test_what_ends_in_another_muscle_is_held_by_the_bones_that_this_one_goes_to():
    half = types.SimpleNamespace(parts=lambda name: [name] if name in ("scapula", "radius", "ulna", "humerus") else [])
    one = types.SimpleNamespace(nodes=np.arange(12).reshape(3, 4), kept=np.ones((2, 6), bool))
    ends = {"biceps_brachii_short": {"from": {"scapula": [0]}, "to": {"biceps_brachii_long": [1]}},
            "brachialis": {"from": {"humerus": [0]}, "to": {"ulna": [2]}}}  # fmt: skip
    bones = ["humerus", "scapula", "radius", "ulna"]
    held = region._held(half, bones, np.arange(4), ends, dict.fromkeys(ends, one))
    bones_of = {name: tuple([k for k, _ in place] for place in places) for name, places in held.items()}
    assert bones_of == {"biceps_brachii_short": ([[1]], [[2]]), "brachialis": ([[0]], [[3]])}
    assert all((share == 1).all() for places in held.values() for place in places for _, share in place)


def test_only_the_fibres_that_come_from_the_bone_that_turns_wake(bar, monkeypatch):
    box_, V = bar.cages["bar"], bar.system.softs[0].V
    low, high = np.flatnonzero(V[:, 1] < 0.001), np.flatnonzero(V[:, 1] > LONG - 0.001)
    side = low[V[low, 0] < 0], low[V[low, 0] > 0]
    ends = {"bar": {"from": {"still": side[0], "turns": side[1]}, "to": {"high": high}}}
    half = types.SimpleNamespace(parts=lambda name: [name])
    monkeypatch.setattr(anatomy, "table", lambda: {"ends": {}})
    held = region._held(half, ["still", "high", "turns"], np.arange(3), ends, bar.cages)
    (_, still), (_, turns) = held["bar"][0]
    flesh, x = box_.kept & bar.fibres["bar"].clear, bar.system.X[box_.corners[:, cells.KUHN]].mean(2)
    assert np.allclose((still + turns)[flesh], 1)
    near = box_.kept & (x[..., 1] < 0.006)
    assert turns[near & (x[..., 0] > 0.006)].min() > 0.6 and turns[near & (x[..., 0] < 0)].max() < 0.1
    mixed = turns[flesh & (x[..., 1] > 0.1)]
    assert np.ptp(mixed) < 0.01 and 0.05 < mixed.mean() < 0.95
    R = np.tile(np.eye(3), (3, 1, 1))
    R[2] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    turned = sum(a * b * region._apart(R, one, other) for one, a in held["bar"][0] for other, b in held["bar"][1])
    assert np.allclose(turned, 90 * turns)


def test_only_the_shared_sheet_joins_the_two_sides_of_the_scapula():
    names = ["infraspinatus", "teres_minor", "teres_major", "subscapularis"]
    sides = {name: box([0.0, 0.0, 0.0], [0.01, 0.1, 0.01], (1, 10, 1)) for name in names}
    ends = {name: {"from": {"scapula": [0]}} for name in names}
    joined = region._grown(types.SimpleNamespace(soft=sides), names, ends)
    for one in names[:3]:
        for other in names[:3]:
            if one != other:
                assert (one, other) in joined
    for name in names[:3]:
        for pair in ((name, "subscapularis"), ("subscapularis", name)):
            assert (pair in joined) == (name == "teres_major")


def test_muscles_of_one_tendon_are_one_near_their_origin_and_slide_further_down(monkeypatch):
    sides = {name: box([x, 0.0, 0.0], [x + 0.01, 0.1, 0.01], (1, 20, 1)) for name, x in (("a", 0.0), ("b", 0.0103))}
    group = {"from": "humerus", "within": 0.03, "muscles": ["a", "b", "elsewhere"]}
    monkeypatch.setattr(anatomy, "table", lambda: {"grown": {"both": group}})
    ends = {name: {"from": {"humerus": np.flatnonzero(V[:, 1] < 0.001)}} for name, (V, _) in sides.items()}
    grown = region._grown(types.SimpleNamespace(soft=sides), ["a", "b"], ends)
    assert set(grown) == {("a", "b"), ("b", "a")}
    for (one, _), points in grown.items():
        V = sides[one][0][points]
        assert 0.02 < V[:, 1].max() <= 0.03 and np.ptp(V[:, 0]) == 0
    assert not region._grown(types.SimpleNamespace(soft=sides), ["a"], ends)
    group = {"to": "ulna", "within": 0.03, "muscles": ["a", "b"]}
    monkeypatch.setattr(anatomy, "table", lambda: {"grown": {"both": group}})
    ends = {name: {"to": {"ulna": np.flatnonzero(V[:, 1] > 0.099)}} for name, (V, _) in sides.items()}
    grown = region._grown(types.SimpleNamespace(soft=sides), ["a", "b"], ends)
    assert all(0.07 <= sides[one][0][points][:, 1].min() < 0.08 for (one, _), points in grown.items()) and grown
    ends = {
        name: {**end, "from": {"humerus": np.flatnonzero(sides[name][0][:, 1] < 0.001)}} for name, end in ends.items()
    }
    twice = {"above": {**group, "within": 0.02}, "below": {"from": "humerus", "within": 0.03, "muscles": ["a", "b"]}}
    monkeypatch.setattr(anatomy, "table", lambda: {"grown": twice})
    for (one, _), points in region._grown(types.SimpleNamespace(soft=sides), ["a", "b"], ends).items():
        up = sides[one][0][points][:, 1]
        assert up.min() == 0 and up.max() == pytest.approx(0.1) and not ((up > 0.031) & (up < 0.079)).any()
    group = {"muscles": ["a", "b"]}
    monkeypatch.setattr(anatomy, "table", lambda: {"grown": {"both": group}})
    grown = region._grown(types.SimpleNamespace(soft=sides), ["a", "b"], {})
    assert all(sides[one][0][points][:, 1].max() == pytest.approx(0.1) for (one, _), points in grown.items())


def test_an_end_that_the_table_names_and_nothing_holds_is_told(monkeypatch):
    monkeypatch.setattr(anatomy, "table", lambda: {"ends": {"soleus": {"from": ["tibia", "femur"], "to": ["heel"]}}})
    half = types.SimpleNamespace(parts=lambda name: ["ribs/R1", "ribs/R2"] if name == "ribs" else [name])
    ends = {"soleus": {"from": {"tibia": np.arange(3)}, "to": {"heel": np.arange(3)}}}
    assert region.lost(half, ["soleus"], ends) == ["soleus on femur"]


def test_the_tone_of_a_muscle_fixed_to_its_bone_all_along_grows_with_the_fibres_that_began():
    V, F = box([-HALF, 0.0, -HALF], [HALF, LONG, HALF], (2, 24, 2))
    own = cage.around(V, F, 0.005)
    lies, end = np.flatnonzero((V[:, 2] < 1e-6 - HALF) & (V[:, 1] > 0.05)), np.flatnonzero(V[:, 1] < 0.001)
    way = fibres.of(own, np.unique(own.nodes[lies]), np.unique(own.nodes[end]), tendon=0.0)
    tone, y = region._Tone(way, own)(1.0), own.X[own.corners[:, cells.KUHN]].mean(2)[..., 1]
    flesh = own.kept & way.clear
    at = lambda low, high: np.median(tone[flesh & (y > low) & (y < high)]) / region.TONE  # noqa: E731
    assert at(0.01, 0.04) == pytest.approx(1, abs=0.02)
    assert at(0.10, 0.11) == pytest.approx(0.5, abs=0.1) and at(0.15, LONG) < 0.2
    strong = region._Tone(way, own, 2 * region.TONE)(1.0)
    assert np.isfinite(strong).all() and strong.max() < 1 and (strong[flesh] >= tone[flesh]).all()


def test_of_two_bones_that_nearly_meet_only_what_faces_the_other_is_left_out_and_the_rims_still_hold():
    V, F = box([0, 0, 0], [0.04, 0.04, 0.02], (4, 4, 2))
    half = types.SimpleNamespace(bones={"low": (V, F), "high": (V + [0, 0, 0.071], F)})
    points = np.concatenate([V, V + [0, 0, 0.021]])
    body, none = np.repeat([0, 1], len(V)), np.full((2 * len(V), 1), -1)
    on = touch.Surfaces.of(points, np.concatenate([F, F + len(V)]), body, body >= 0, none, np.zeros(len(points)))
    solid = [equilibrium.Bone(name, *half.bones[name]) for name in ("low", "high")]
    system = types.SimpleNamespace(on=on, first_face=[0, len(F)], softs=[], bones=solid)
    own = region.Region(system, [], ["low", "high"], half, {}, {}, joints=[(0, 1), (1, 0)])
    T = np.tile(np.eye(4), (2, 1, 1))
    assert not own.shut(T).any()
    T[1, 2, 3] = -0.05
    on.bare, _ = own.shut(T)
    flat = np.ptp(points[on.faces][:, :, 2], axis=1) == 0
    level = points[on.faces][:, :, 2].mean(1)
    facing = flat & ((np.abs(level - 0.02) < 1e-9) | (np.abs(level - 0.021) < 1e-9))
    assert np.array_equal(on.bare, facing)
    (gone, edges, _), *_ = on.covered()
    inner = ((points[:, :2] > 0.001) & (points[:, :2] < 0.039)).all(1)
    between = (points[:, 2] > 0.019) & (points[:, 2] < 0.022)
    assert np.array_equal(gone, inner & between)
    ends = points[on.edges][:, :, :2]
    rim = (np.isin(ends.round(6), [0, 0.04]) & (np.ptp(ends, axis=1, keepdims=True) < 1e-9)).any((1, 2))
    assert not edges[rim].any() and edges[gone[on.edges].any(1)].all()
    T[1, 2, 3] = -0.056
    on.bare, _ = own.shut(T)
    middle = on.faces[on.bare]
    level = (points[middle][:, :, 2] + np.where(middle[:, :1] >= len(V), -0.006, 0)).mean(1)
    assert level.min() > 0.0149 and level.max() < 0.0201 and np.ptp(points[middle][:, :, 2], axis=1).any()
    T[1, 2, 3] = -0.048
    parted, tight = own.shut(T)
    looked = own._looked[1]
    assert np.array_equal(parted, facing) and tight[facing].all() and tight.sum() > facing.sum()
    assert np.array_equal(own.shut(T), [parted, tight]) and own._looked[1] is looked
    T[1, 2, 3] = -0.045
    assert np.array_equal(own.shut(T), [facing, facing])
    own.parted = 0.004
    parted, tight = own.shut(T)
    assert not parted.any() and np.array_equal(tight, facing)
    T[1, 2, 3] = -0.041
    on.bare, tight = own.shut(T)
    assert not tight.any() and on.covered()[0] is None
    T[1, 2, 3] = -0.045
    system.bones = [equilibrium.Bone(f"beside/{one.name}", one.V, one.F) for one in solid]
    half.bones = {f"beside/{name}": mesh for name, mesh in half.bones.items()}
    walls = region.Region(system, [], ["beside/low", "beside/high"], half, {}, {}, joints=[(0, 1), (1, 0)])
    assert np.array_equal(walls.shut(T), [facing, facing])


def test_bones_that_glide_on_each_other_close_nothing_and_those_that_come_nearer_do():
    V, F = box([0, 0, 0], [0.04, 0.04, 0.02], (4, 4, 2))
    half = types.SimpleNamespace(bones={"low": (V, F), "high": (V + [0, 0, 0.023], F)})
    system = types.SimpleNamespace(on=types.SimpleNamespace(faces=F), first_face=[0], softs=[],
                                   bones=[equilibrium.Bone("low", V, F)])  # fmt: skip
    own = region.Region(system, [], ["low", "high"], half, {}, {}, joints=[(0, 1)])

    def opened(*by):
        T = np.tile(np.eye(4), (2, 1, 1))
        T[1, :3, 3] = by
        return own.shut(T)[0]

    top = np.ptp(V[F][:, :, 2], axis=1) + np.abs(V[F][:, :, 2].mean(1) - 0.02) < 1e-9
    assert not opened(0, 0, 0).any() and not opened(0.02, 0.01, 0).any() and not opened(0.02, 0, -0.0008).any()
    assert np.array_equal(opened(0, 0, -0.0015), top)


def test_bones_that_no_joint_closes_are_told_where_one_lies_in_the_other(monkeypatch):
    block = lambda z: box([0, 0, z], [0.03, 0.03, z + 0.03], (3, 3, 3))  # noqa: E731
    names = ["humerus", "ulna", "ribs/R7", "beside/ribs"]
    half = types.SimpleNamespace(bones=dict(zip(names, map(block, (0, 0.032, 0.06, 0.06)))))
    joints = [(a, b) for a in range(4) for b in range(4) if a != b]
    own = region.Region(None, [], names, half, {}, {}, joints=joints)

    def moved(_, down):
        T = np.tile(np.eye(4), (4, 1, 1))
        T[1:, 2, 3] = np.multiply([-0.2, -1, -1], down)
        return T

    monkeypatch.setattr(region.Region, "matrices", moved)
    assert own.clash(0.0) == own.clash(0.025) == []
    assert {frozenset(pair) for pair in own.clash(0.04)} == {frozenset(("humerus", "ribs/R7"))}
    in_walls = {frozenset(("humerus", bone)) for bone in ("ribs/R7", "beside/ribs")}
    assert {frozenset(pair) for pair in own.clash(0.04, walls=True)} == in_walls


def test_flesh_where_bones_close_on_each_other_gives_way_and_the_rest_does_not():
    V, F = box([0.0002, -0.0135, 0.0002], [0.1598, 0.0135, 0.0008], (20, 3, 1))
    V = np.where(V[:, :1] > 0.05, V * [1, 1, 8], V)
    own, bones, alone = cage.around(V, F, 0.008), ["low", "near", "far"], np.array([0, 1, 2])
    half = types.SimpleNamespace(bones={
        "low": box([-0.01, -0.02, -0.02], [0.2, 0.02, 0.0], (24, 4, 2)),
        "near": box([-0.01, -0.02, 0.001], [0.045, 0.02, 0.02], (6, 4, 2)),
        "far": box([0.1, -0.02, 0.03], [0.2, 0.02, 0.05], (10, 4, 2))})  # fmt: skip
    still = np.tile(np.eye(4), (2, 1, 1))
    down = still.copy()
    down[1, 2, 3] = -0.029
    middle = own.X[np.maximum(own.corners, 0)].mean(1)[:, 0]
    cleft, beyond = (middle > 0.005) & (middle < 0.025), (middle > 0.06) & (middle < 0.09)
    placed = dict.fromkeys(bones, still)
    shut = region._squeezed(half, own, bones, alone, placed)
    assert shut[cleft].all() and not shut[middle > 0.06].any()
    closed = region._squeezed(half, own, bones, alone, placed | {"far": down})
    assert closed[cleft].all() and closed[middle > 0.12].any() and not closed[beyond].any()
    assert not region._squeezed(half, own, bones, 0 * alone, placed | {"far": down}).any()
    down[1, 2, 3] = -0.02
    assert np.array_equal(region._squeezed(half, own, bones, alone, placed | {"far": down}), shut)
    for share, gives in ((0.5, True), (0.2, False)):
        pressed = region._squeezed(half, own, bones, alone, placed | {"far": down}, [["far", "low", share]])
        assert pressed[middle > 0.12].any() == gives and pressed[cleft].all() and not pressed[beyond].any()
    along = np.tile([1.0, 0, 0], (*own.kept.shape, 1))
    way = types.SimpleNamespace(tendon=np.zeros(own.kept.shape), direction=along, clear=own.kept)
    firm, soft = (region._material(own, way, gives=np.where(shut, g, 1.0)) for g in (1.0, region.GIVES))
    assert np.allclose(soft[0][shut], region.GIVES * firm[0][shut]) and np.array_equal(soft[0][~shut], firm[0][~shut])
    assert np.allclose(soft[3][shut], region.GIVES * firm[3][shut])


def test_the_faces_of_a_bone_are_cut_finer_where_another_comes_and_its_surface_stays_the_same():
    V, F = box([0, 0, 0], [0.09, 0.03, 0.01], (6, 2, 1))
    half = types.SimpleNamespace(bones={"low": (V, F), "high": box([0, 0, 0.03], [0.02, 0.03, 0.05], (1, 1, 1)),
                                        "with": box([0.08, 0, 0.012], [0.09, 0.03, 0.02], (1, 1, 1))})  # fmt: skip
    still, down = np.eye(4), np.eye(4)
    down[2, 3] = -0.022
    placed = {"low": [still, still], "high": [still, down], "with": [still, still]}
    placed = {name: np.array(T) for name, T in placed.items()}
    W, G = region._finer(half, ["low", "high", "with"], np.array([0, 1, 0]), placed)["low"]
    side = np.linalg.norm(W[G] - W[np.roll(G, 1, axis=1)], axis=2).max(1)
    middle = W[G].mean(1)
    top = middle[:, 2] > 0.0099
    assert side[top & (middle[:, 0] < 0.02)].max() <= region.FINER and side[middle[:, 0] > 0.06].min() > 0.01
    was, now = (meshops.face_areas(*mesh).sum() for mesh in ((V, F), (W, G)))
    assert np.array_equal(W[: len(V)], V) and now == pytest.approx(was)
    assert 2 * len(meshops.edges_of(G)[0]) == 3 * len(G)
    flat = np.abs(W[len(V) :] - np.clip(W[len(V) :], [0, 0, 0], [0.09, 0.03, 0.01])).max()
    assert flat < 1e-15 and np.isclose(W, [0, 0, 0]).any(1)[len(V) :].any()


def test_a_wall_closes_only_where_the_other_comes_near_and_holds_where_it_does_not():
    V, F = np.array([[0, 0, 0], [30, 0, 0], [0, 30, 0]]) * 0.001, np.array([[0, 1, 2]])
    names, T = ["beside/a", "beside/b"], np.tile(np.eye(4), (2, 1, 1))
    half = types.SimpleNamespace(bones=dict(zip(names, [(V, F), (V[[0, 2, 1]] / 5 + [0, 0, 0.0503], F)])))
    T[1, 2, 3] = -0.05
    W, G = region._finer(half, names, [0, 1], {name: T[k : k + 1] for k, name in enumerate(names)}, 0.008)[names[0]]
    system = types.SimpleNamespace(softs=[], first_face=[0], bones=[equilibrium.Bone(names[0], W, G)],
                                   on=types.SimpleNamespace(faces=G))  # fmt: skip
    shut = region.Region(system, [], names, half, {}, {}, joints=[(0, 1)]).shut(T)[0]
    assert shut[(G == 0).any(1)].all() and not shut[(G == 1).any(1)].any()
    assert meshops.face_areas(W, G).sum() == pytest.approx(meshops.face_areas(V, F).sum())


def test_a_wall_is_open_where_a_bone_that_moves_against_it_comes_by():
    V, F = box([0, 0, 0], [0.2, 0.02, 0.01], (20, 2, 1))
    bones = {"stands": box([0, 0, -0.05], [0.2, 0.02, -0.03], (4, 1, 1)), "beside/stands": (V, F),
             "comes": box([0.0, 0, 0.06], [0.04, 0.02, 0.08], (2, 1, 1))}  # fmt: skip
    half = anatomy.Half(None, {}, bones, dict.fromkeys(bones, np.ones(1)))
    still, down = np.eye(4), np.eye(4)
    down[2, 3] = -0.045
    placed = {"stands": np.array([still, still]), "comes": np.array([still, down])}
    alike = np.array([0, 1])

    def of(placed, room):
        return region._opened(half, ["stands", "comes"], alike, placed, room).bones["beside/stands"]

    W, G = of(placed, 0.01)
    top = W[W[:, 2] > 0.009, 0]
    assert 0.04 < top.min() < 0.06 and top.max() == 0.2 and set(np.unique(G)) == set(range(len(W)))
    assert (W[:, 2] == 0).sum() == (V[:, 2] == 0).sum()
    assert len(of(placed, 0.004)[1]) == len(of(dict(placed, comes=np.array([still, still])), 0.01)[1]) == len(F)


@pytest.mark.parametrize("open_sheet", [False, True])
def test_oriented_rays_and_the_open_boundary_agree_with_solid_angles(open_sheet, monkeypatch):
    from pipeline.tissue import measure

    V, F = box([-1, -2, -3], [1, 2, 3], (2, 3, 4))
    if open_sheet:
        F = F[::2]
    rng = np.random.default_rng(728)
    points = np.concatenate([V, V[F].mean(1), rng.uniform([-2, -3, -4], [2, 3, 4], (400, 3))])
    for faces in (F, F[:, ::-1], np.tile(F, (2, 1))):
        expected = measure.winding(points, V, faces) > 0.5
        assert np.array_equal(anatomy.inside(points, V, faces), expected)
    empty = measure.Enclosure(V, F[:0])
    assert not empty.inside(points).any()
    assert not len(empty.inside(points[:0]))
    monkeypatch.setattr(measure, "_rays", lambda: None)
    assert np.array_equal(measure.Enclosure(V, F).inside(points), measure.winding(points, V, F) > 0.5)


def test_open_surfaces_keep_the_direction_and_multiplicity_of_their_boundary():
    from pipeline.tissue import measure

    rng = np.random.default_rng(7792)
    for count in (1, 8, 24):
        V = rng.normal(size=(20, 3)) * 0.02 + [0.2, 1.0, -0.5]
        F = np.array([rng.choice(len(V), 3, replace=False) for _ in range(count)])
        points = V.mean(0) + rng.normal(size=(200, 3)) * 0.01
        for faces in (F, np.concatenate([F, F[:, ::-1], F])):
            assert np.array_equal(anatomy.inside(points, V, faces), measure.winding(points, V, faces) > 0.5)


def test_only_nodes_at_the_same_position_can_meet_across_two_grid_sizes():
    V, F = box([-0.009, -0.003, -0.003], [0.009, 0.003, 0.003], (4, 2, 2))
    wide, fine = (cage.around(V, F, h) for h in (0.008, 0.004))
    pairs = region._matching(fine, wide)
    meet = [(a, b) for a, b in pairs if b is not None]
    assert 0 < len(meet) < len(pairs)
    assert [(b, a) for a, b in region._matching(wide, fine) if b is not None] == sorted(meet, key=lambda x: x[1])
    i, j = np.array(meet).T
    np.testing.assert_array_equal(fine.X[i], wide.X[j])
    np.testing.assert_array_equal(fine.place[i], 2 * wide.place[j])


def test_a_misspelt_muscle_cannot_silently_keep_the_coarse_grid():
    with pytest.raises(ValueError, match="missing"):
        region.build(None, ["bar"], [], half_side=["missing"])


def test_grown_bonds_prefer_nodes_supported_from_both_sides():
    pairs = [(5, 0), (1, 2), (3, None), (6, 8), (9, 7)]
    a, b = {1, 3, 5}, {0, 7}
    assert region._joined(pairs, a, b, True) == [(5, 0)]
    assert region._joined(pairs, a, b, False) == [(5, 0), (1, 2), (9, 7)]
    assert region._joined(pairs, {1, 3}, b, True) == [(5, 0), (1, 2), (9, 7)]


def test_reinforcing_a_joint_keeps_the_rim_and_its_material():
    own = _bar()
    s = own.system
    s._hold()
    before, pins, local = s.firmness[2], s.firm.copy(), s.straying.copy()
    material = s.cells.bulk.copy()
    assert s.membrane is None and not s.cells.padding.any()
    flesh = s.on.faces[: s.first_face[1]]
    region._reinforce(s, flesh, volume=3.0, local=2.0, pins=2.0)
    assert s.membrane is not None and s.cells.padding.shape == s.cells.volume.shape
    assert s.firmness[2] == 3.0 * before
    assert np.array_equal(s.firm[s.core], 2.0 * pins[s.core])
    assert np.array_equal(s.firm[~s.core], pins[~s.core])
    assert np.array_equal(s.cells.firm, 2.0 * local)
    assert np.array_equal(s.cells.bulk, material)


def test_the_skin_is_firm_on_flesh_that_a_joint_squeezes_and_supple_on_a_belly_that_has_to_thicken():
    s = _bar().system
    flesh = s.on.faces[: s.first_face[1]]
    s.on.gives = np.zeros(len(s.rest), bool)
    s.on.gives[flesh[0, 0]] = True
    region._reinforce(s, flesh, volume=3.0, local=2.0, pins=2.0)
    whole = sheet.Sheet.of(s.rest, flesh, region.THICK, region.FASCIA * region.MU)
    squeezed = (flesh == flesh[0, 0]).any(1)
    assert 0 < squeezed.sum() < len(flesh)
    share = s.membrane.scale / (whole.volume * whole.mu)
    assert np.allclose(share[squeezed], 1) and np.allclose(share[~squeezed], region.SUPPLE)


def test_reinforcement_invalidates_a_result_without_changing_its_grid():
    from pipeline.tissue import solve

    own = _bar()
    old, layout = solve._stamp(own), solve._layout(own)
    own.reinforce = {"volume": 3.0, "local": 2.0, "pins": 2.0}
    assert solve._layout(own) == layout
    assert solve._stamp(own) != old
