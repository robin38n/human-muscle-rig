import json
import pickle

import numpy as np
import pytest

from pipeline import catalog, limits, meshops, model, pose
from pipeline.checks import body, places
from pipeline.paths import BODIES, build_of
from tests.shapes import chain_skeleton

BENT = {"j1": {"flexion": 60}}


def patch(at, n=81, m=None):
    m = m or n
    s, t = (k.ravel() for k in np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m), indexing="ij"))
    V = np.stack(np.broadcast_arrays(*at(s, t)), axis=1).astype(float)
    a = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
    return V, np.concatenate([np.stack([a, a + m, a + 1], 1), np.stack([a + m, a + m + 1, a + 1], 1)])


def sheet(size=0.03, depth=0.0, x=0.0):
    def at(s, t):
        u, v = 2 * s - 1, 2 * t - 1
        angle = np.arctan2(v, u)
        far = np.maximum(abs(u), abs(v)) * (size(angle) if callable(size) else size)
        across, up = far * np.cos(angle), far * np.sin(angle)
        return x + across, 0.3 + up, depth(across, up) if callable(depth) else depth

    return patch(at)


def cord(width=0.004, low=0.2, z=0.0):
    def at(s, t):
        return width * np.cos(2 * np.pi * s), low + (0.4 - low) * t, z + width * np.sin(2 * np.pi * s)

    return patch(at, 13, 101)


def half(way, apart):
    return patch(lambda s, t: (way * apart / 2 + 0.05 * (s - (way < 0)), 0.25 + 0.1 * t, 0.0))


def still(V):
    return np.zeros(len(V))


def over_the_joint(V):
    return (V[:, 1] > 0.3).astype(float)


def along(V):
    return np.clip((V[:, 1] - 0.2) / 0.2, 0, 1)


def muscle(name, mesh, moved=still):
    return name, "muscles", mesh, moved


def bone(mesh, moved=still):
    return "bone", "bones", mesh, moved


def made(*parts):
    skeleton = chain_skeleton()
    skeleton.names[2], skeleton.axes["head"] = "head", skeleton.axes.pop("j2")
    cells = {name: 128 + n for n, name in enumerate(dict.fromkeys(name for name, *_ in parts))}
    layers = {}
    for name, layer, (V, F), moved in parts:
        layers.setdefault(layer, []).append((V, F, moved(V), np.full(len(V), cells[name], np.uint16)))
    built = {}
    for layer, own in layers.items():
        V, F = meshops.merge([(V, F) for V, F, *_ in own])
        share, cell = (np.concatenate([part[k] for part in own]) for k in (2, 3))
        weights = np.stack([1 - share, share, 0 * share, 0 * share], axis=1).astype(np.float32)
        joints = np.tile([0, 1, 0, 0], (len(V), 1)).astype(np.uint16)
        built[layer] = model.Layer(layer, V.astype(np.float32), V, None, joints, weights, F, cell, np.ones(len(V)))
    kinds = {name: catalog.Structure(name, cells[name], layer, "midline", "g", {}) for name, layer, *_ in parts}
    return model.Model(skeleton, built, [model.Instance(name, s, s.cell, "m") for name, s in kinds.items()])


def table(kind, limit, spec=None, **more):
    place = {"where": "here", "pose": "posed", "view": [0, 0], "radius": 45, "at": {"male": [0, 0.3, 0]}, "of": ["a"]}
    place |= {"measures": {kind: {"limit": limit} | more}}
    everything = {"poses": ["posed"], "others": {"creased": 1, "stretched": 1}, "limits": {}}
    return {"poses": {"posed": spec or {}}, "places": {"spot": place}, "everywhere": everything}


def swelling(x, y):
    return 0.006 * np.exp(-(x**2 + y**2) / 0.03**2)


def pitted(x, y):
    return swelling(x, y) - 0.005 * np.exp(-((x - 0.01) ** 2 + y**2) / 0.004**2)


def toothed(angle):
    return 0.03 + 0.004 * np.sign(np.sin(16 * angle))


def halves(apart):
    return muscle("a", half(-1, apart)), muscle("b", half(1, apart)), muscle("c", sheet(0.08, -0.03))


def on_a_bone(moved):
    return muscle("a", cord(low=0.3, z=0.006), moved), bone(cord(0.005, low=0.28), over_the_joint)


def turned_over(mesh):
    V, F = mesh
    return V, F[:, ::-1]


def flapped(*_):
    return [muscle("a", sheet(0.08)), muscle("a", sheet(0.015, 0.005))]


DISC, BENEATH, FAR = muscle("a", sheet()), muscle("b", sheet(0.08, -0.03)), sheet(depth=0.05)
AT_REST = {
    "a pit": ("creased", 0.2, {}, [muscle("a", sheet(0.08, swelling))], [muscle("a", sheet(0.08, pitted))]),
    "a flap": ("creased", 0.2, {}, [muscle("a", sheet(0.08))], flapped()),
    "teeth": ("ragged", 0.7, {}, [DISC], [muscle("a", sheet(toothed))]),
    "an island": ("ragged", 0.7, {}, [DISC], [DISC, muscle("a", sheet(0.004, x=0.037))]),
    "a slit": ("open", 0.5, {"of": ["a", "b"], "across": 6}, halves(0.0002), halves(0.006)),
    "bare bone": ("open", 0.5, {"bare": ["bone"]}, [DISC, bone(sheet(0.008, -0.002))],
                  [DISC, bone(sheet(0.008, 0.002))]),
    "an inner side": ("open", 0.5, {}, [DISC], [muscle("a", turned_over(sheet()))]),
    "a changed order": ("over", 0.5, {"of": ["b"], "under": ["a"]}, [DISC, BENEATH],
                        [DISC, muscle("b", sheet(0.08, 0.01))]),
    "a thick end": ("proud", 6, {}, [muscle("a", sheet(depth=-0.028)), BENEATH],
                    [muscle("a", sheet(depth=-0.02)), BENEATH]),
}  # fmt: skip
POSED = {
    "strings": ("stretched", 0.5, {}, [muscle("a", FAR)], [muscle("a", FAR, over_the_joint)]),
    "a kink": ("bent", 25, {}, [muscle("a", cord(), along)], [muscle("a", cord(), over_the_joint)]),
    "a loose tendon": ("loose", 1, {"bones": ["bone"]}, on_a_bone(over_the_joint), on_a_bone(still)),
}


@pytest.mark.parametrize("name", [*AT_REST, *POSED])
def test_a_clean_shape_passes_and_a_spoilt_one_fails(name):
    kind, limit, more, clean, spoilt = (AT_REST | POSED)[name]
    asked = table(kind, limit, BENT if name in POSED else None, **more)
    ok, detail = places.check_places(made(*clean), asked)
    assert ok, detail
    ok, detail = places.check_places(made(*spoilt), asked)
    assert not ok and f"spot, here: {kind} " in detail, detail


def test_a_limit_of_one_body_leaves_the_other_out():
    asked = table("open", {"female": 0.5}, bare=["bone"])
    asked["places"]["spot"]["measures"]["ragged"] = {"limit": 1}
    assert set(places.measured(made(DISC, bone(sheet(0.008, 0.002))), asked)) == {("spot", "ragged")}


def test_what_is_beyond_its_limit_is_told_the_worst_first():
    found = {(name, "bent"): value for name, value in zip("abcdefgh", range(8, 0, -1))}

    def said(name, kind, value):
        return f"{name} {value}"

    ok, detail = places.told(found, dict.fromkeys(found, 1.5), said)
    assert not ok and detail.startswith("7 of 8 measures beyond their limits: a 8 (limit 1.5); b 7 (limit 1.5); ")
    assert detail.endswith("e 4 (limit 1.5); 2 more")
    ok, detail = places.told(found, dict.fromkeys(found, 8), said)
    assert ok and detail == "8 measures within their limits, the closest: a 8 (limit 8)"


@pytest.mark.parametrize(
    "spoil, problem",
    [
        (lambda t: t["places"]["spot"].update(pose="gone"), "spot: no pose 'gone'"),
        (lambda t: t["places"]["spot"]["measures"].update(gone={"limit": 1}), "spot: nothing measures 'gone'"),
        (lambda t: t["everywhere"]["poses"].append("gone"), "everywhere: no pose 'gone'"),
    ],
)
def test_a_table_that_names_what_is_not_there_is_refused(tmp_path, spoil, problem):
    path, asked = tmp_path / "smooth.yaml", table("bent", 1)
    path.write_text(json.dumps(asked))
    assert places.load(path) == asked
    spoil(asked)
    path.write_text(json.dumps(asked))
    with pytest.raises(ValueError, match=problem):
        places.load(path)


def test_the_table_names_structures_that_exist():
    known, asked = {s.id for s in catalog.load()}, places.load()
    for name, place in asked["places"].items():
        ways = [place, *place["measures"].values()]
        named = {sid for way in ways for key in ("of", "follow", "under", "bones", "bare") for sid in way.get(key, ())}
        assert named <= known, (name, named - known)
    assert set(asked["everywhere"]["limits"]) <= known


@pytest.fixture(scope="module", params=BODIES)
def built(request):
    stored = build_of(request.param) / "model.pkl"
    if not stored.exists():
        pytest.skip("build the model first")
    return pickle.loads(stored.read_bytes())


def test_every_place_shows_its_muscles(built):
    asked, figure = places.load(), places.Figure(built)
    for name, place in asked["places"].items():
        look = places.Look(figure, figure.posed(asked["poses"][place["pose"]]), place)
        assert look.area(look.own(place.get("follow", place["of"]))) > 0.2, name


def test_the_poses_for_all_muscles_are_within_the_limits_of_the_joints(built):
    asked, motion = places.load(), pose.Motion(built.skeleton, [])
    motion.poses.update({name: asked["poses"][name] for name in asked["everywhere"]["poses"]})
    assert not body.outside_limits(motion, limits.Together(built.skeleton))


def test_the_muscles_stay_smooth_place_by_place(built):
    ok, detail = places.check_places(built)
    assert ok, detail
