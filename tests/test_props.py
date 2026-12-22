import json
import re
from dataclasses import replace

import jsonschema
import numpy as np
import pytest

from pipeline import props
from pipeline.paths import ROOT
from pipeline.props import Prop

BAR = Prop("bar", "cylinder", (0.0, 2.0, 0.1), axis="x", radius=0.02, length=1.0)
POST = Prop("post", "cylinder", (0.5, 1.0, 0.0), axis="y", radius=0.05, length=2.0)
BOX = Prop("box", "box", (0.0, 0.25, 0.0), size=(0.4, 0.5, 0.6))
RING = Prop("ring", "ring", (-0.25, 3.0, 0.0), radius=0.104, strap=0.5, tube=0.014)
DRAWN = json.loads((ROOT / "tests" / "data" / "equipment.json").read_text(encoding="utf-8"))
DRAWN.pop("$comment")


def test_distance_is_measured_to_the_surface_and_negative_inside():
    points = [[0, 0.25, 0], [0.3, 0.25, 0], [0, 0.6, 0], [0.5, 0.9, 0], [0.19, 0.25, 0]]
    assert np.allclose(BOX.distance(points), [-0.2, 0.1, 0.1, 0.5, -0.01])
    # on the axis, beside it, beyond its end, off its rim, and just inside the surface
    points = [[0.2, 2.0, 0.1], [0, 2.05, 0.1], [0.7, 2.0, 0.1], [0.53, 2.06, 0.1], [0, 2.0, 0.115]]
    assert np.allclose(BAR.distance(points), [-0.02, 0.03, 0.2, 0.05, -0.005])
    assert np.allclose(POST.distance([[0.5, 0.3, 0.0], [0.5, 2.5, 0.0], [0.6, 1.0, 0.0]]), [-0.05, 0.5, 0.05])


@pytest.mark.parametrize("prop, volume", [(BOX, 0.4 * 0.5 * 0.6), (BAR, np.pi * 0.02**2), (POST, np.pi * 0.05**2 * 2)])
def test_the_mesh_of_a_prop_is_its_surface_facing_outwards(prop, volume):
    V, F = prop.mesh(segments=96)
    enclosed = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6
    assert np.isclose(enclosed, volume, rtol=2e-3)
    assert np.abs(prop.distance(V)).max() < 1e-9  # every vertex lies on the surface
    normals = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    assert (prop.distance(V[F].mean(axis=1) + 1e-3 * normals) > 0).all()


def test_a_cylinder_holds_on_its_axis_and_a_box_on_a_face():
    line = BAR.target()
    assert line.kind == "line" and np.allclose(line.point, [0, 2.0, 0.1]) and np.allclose(line.direction, [1, 0, 0])
    point = BAR.target(at=-0.3)
    assert point.kind == "point" and np.allclose(point.point, [-0.3, 2.0, 0.1])
    top, back, right = BOX.target(), BOX.target(face="back"), BOX.target(face="right")
    assert top.kind == "plane" and np.allclose(top.point, [0, 0.5, 0]) and np.allclose(top.direction, [0, 1, 0])
    assert np.allclose(back.point, [0, 0.25, -0.3]) and np.allclose(back.direction, [0, 0, -1])
    assert np.allclose(right.point, [-0.2, 0.25, 0]) and np.allclose(right.direction, [-1, 0, 0])
    floor = props.floor()
    assert floor.kind == "plane" and np.allclose(floor.point, 0) and np.allclose(floor.direction, [0, 1, 0])
    assert np.isclose(top.miss([3.0, 0.52, -4.0]), 0.02) and np.isclose(line.miss([9.0, 2.03, 0.14]), 0.05)
    assert np.isclose(point.miss([-0.3, 2.0, 0.4]), 0.3)


def test_a_prop_carries_what_is_held_on_it_only_within_its_own_extent():
    line, top = BAR.target(), BOX.target()
    assert BAR.carries(line, [0.49, 2.3, 0.4]) and not BAR.carries(line, [0.51, 2.0, 0.1])
    assert BAR.carries(line, [0.51, 2.0, 0.1], margin=0.02)
    assert BOX.carries(top, [0.19, 0.9, -0.29]) and not BOX.carries(top, [0.21, 0.5, 0.0])
    assert not BOX.carries(BOX.target(face="front"), [0.0, 0.6, 0.3])


def test_setups_are_read_checked_and_listed_as_they_were_written():
    written = {
        "rack": {
            "props": [
                {"id": "bar", "kind": "cylinder", "axis": "x", "radius": 0.02, "length": 1, "at": [0, 2, 0.1]},
                {"id": "box", "kind": "box", "size": [0.4, 0.5, 0.6], "at": [0, 0.25, 0]},
            ]
        },
        "nothing": {},
    }
    setups = props.load(written)
    assert setups["rack"] == {"bar": BAR, "box": BOX} and setups["nothing"] == {}
    listed = {"props": [prop.describe() for prop in setups["rack"].values()]}
    bar = {"id": "bar", "kind": "cylinder", "at": [0.0, 2.0, 0.1], "axis": "x", "radius": 0.02, "length": 1.0}
    assert listed["props"][0] == bar
    assert props.load({"rack": listed}) == {"rack": setups["rack"]}


@pytest.mark.parametrize(
    "prop, problem",
    [
        ({"id": "floor", "kind": "box", "size": [1, 1, 1], "at": [0, 0, 0]}, "needs an id of its own"),
        ({"id": "a", "kind": "sphere", "radius": 1, "at": [0, 0, 0]}, "must be a box, a cylinder, a ring or a band"),
        ({"id": "a", "kind": "ring", "at": [0, 3, 0], "strap": 0.5, "radius": 0.1}, "a ring has at, id, kind, radius"),
        ({"id": "a", "kind": "ring", "at": [0, 3, 0], "strap": 0.5, "radius": 0.01, "tube": 0.02}, "tube < radius"),
        ({"id": "a", "kind": "box", "at": [0, 0, 0]}, "a box has at, id, kind, size"),
        ({"id": "a", "kind": "cylinder", "axis": "up", "radius": 1, "length": 1, "at": [0, 0, 0]}, "axis must be"),
        ({"id": "a", "kind": "box", "size": [1, 0, 1], "at": [0, 0, 0]}, "sizes must be positive"),
    ],
)
def test_a_prop_that_is_not_a_box_or_a_cylinder_with_a_size_is_an_error(prop, problem):
    with pytest.raises(ValueError, match=problem):
        props.load({"s": {"props": [prop]}})
    twice = {"id": "a", "kind": "box", "size": [1, 1, 1], "at": [0, 0, 0]}
    with pytest.raises(ValueError, match="needs an id of its own"):
        props.load({"s": {"props": [twice, twice]}})


def test_props_are_listed_in_the_form_the_metadata_schema_asks_for():
    schema = json.load(open(ROOT / "schema" / "metadata.schema.json", encoding="utf-8"))
    setups = {**schema["properties"]["setups"], "$defs": schema["$defs"]}
    listed = {"files": props.files("rack"), "props": [BAR.describe(), POST.describe(), BOX.describe()]}
    jsonschema.validate({"rack": listed}, setups)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"rack": {**listed, "props": [{**BOX.describe(), "radius": 1.0}]}}, setups)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"rack": {"props": listed["props"]}}, setups)  # without files


def test_static_meshes_sit_about_their_own_centre_with_unit_normals():
    meshes = props.static_meshes({"bar": BAR, "box": BOX})
    assert [m["name"] for m in meshes] == ["bar", "box"] and meshes[0]["at"] == BAR.at
    for mesh, prop in zip(meshes, (BAR, BOX)):
        ((V, _, N, material),) = mesh["surfaces"]
        assert material == props.PLAIN
        assert np.allclose(V.max(0) - V.min(0), 2 * prop.half) and np.allclose(V.min(0) + V.max(0), 0)
        assert np.allclose(np.linalg.norm(N, axis=1), 1)
        assert (np.einsum("ij,ij->i", N, V) > -1e-9).all()  # a convex prop: normals point away
    (mark,) = props.static_meshes({"mark": replace(BAR, finish="none")})
    assert mark == {"name": "bar", "at": BAR.at, "children": []}  # an empty node, as nothing of it is drawn


@pytest.mark.parametrize("name", DRAWN)
def test_a_prop_is_drawn_as_its_words_say(name):
    """The viewer's drawing is held to the same corners and triangles (viewer/src/engine/props.test.ts)."""
    wanted = DRAWN[name]
    prop = props.load({"s": {"props": [wanted["prop"]]}})["s"]["a"]
    assert prop.describe() == wanted["prop"]
    assert {material: len(F) for _, F, material in prop.drawn()} == wanted["triangles"]
    if not wanted["triangles"]:
        return
    V, _ = prop.mesh()
    assert np.allclose(V.min(0), wanted["low"], atol=1e-9) and np.allclose(V.max(0), wanted["high"], atol=1e-9)
    for V, F, N, _ in prop.surfaces():
        assert np.allclose(np.linalg.norm(N, axis=1), 1)
        facing = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        assert (np.einsum("ij,ij->i", facing, N[F].mean(axis=1)) > 0).all()  # outward, as the normals of its corners


def test_the_words_of_a_prop_leave_its_solid_as_it_is_but_for_the_bend():
    P = np.random.default_rng(0).uniform([-0.6, 1.7, -0.3], [0.6, 2.3, 0.5], (500, 3))
    for plain, words in ((BAR, {"edge": 0.02, "finish": "foam"}), (BOX, {"edge": 0.05, "finish": "wood"})):
        prop = replace(plain, **words)
        assert np.array_equal(prop.distance(P), plain.distance(P)) and np.array_equal(prop.bounds(), plain.bounds())
        assert all(np.array_equal(a, b) for (a, _), (b, _) in zip(prop.cores(), plain.cores()))
        assert np.array_equal(prop.target().point, plain.target().point)


def test_a_bent_bar_is_solid_along_its_curves_and_holds_a_hand_on_its_straight_part():
    bar = Prop("bar", "cylinder", (0.25, 1.1, 0.0), axis="z", radius=0.014, length=1.2, bend=0.12)
    leg = Prop("leg", "cylinder", (0.25, 0.55, 0.6), axis="y", radius=0.014, length=1.1, bend=0.12)
    out = 0.12 * np.sqrt(0.5)  # halfway round a curve, from its middle
    points = [[0.25, 1.1, 0.4], [0.25, 0.98 + out, 0.48 + out], [0.25, 0.98, 0.6], [0.25, 1.1, 0.6], [0.25, 0.98, 0.48]]
    corner = 0.12 * (np.sqrt(2) - 1) - 0.014  # the square corner that a plain bar and post would fill lies free
    assert np.allclose(bar.distance(points), [-0.014, -0.014, -0.014, corner, 0.106], atol=1e-9)
    ((axis, radius),) = bar.cores()
    assert radius == 0.014 and np.allclose(bar.distance(axis), -0.014) and np.allclose(axis[[0, -1], 2], [-0.6, 0.6])
    ((axis, _),) = leg.cores()
    assert np.allclose(axis[:, 1], [0.0, 0.98]) and np.isclose(leg.distance([[0.25, 1.0, 0.6]])[0], 0.02)
    line = bar.target()
    assert np.allclose(line.point, bar.at) and np.allclose(line.direction, [0, 0, 1])
    assert bar.carries(line, [0.25, 1.1, 0.47]) and not bar.carries(line, [0.25, 1.1, 0.49])


def test_each_finish_has_a_look_and_the_schemas_and_the_guide_name_it():
    looks = props.finishes()
    assert set(looks) == {props.PLAIN, *props.FINISHES}
    schema = json.load(open(ROOT / "schema" / "metadata.schema.json", encoding="utf-8"))
    jsonschema.validate(looks, {**schema["properties"]["finishes"], "$defs": schema["$defs"]})
    motion = json.load(open(ROOT / "schema" / "motion.schema.json", encoding="utf-8"))
    for words in ("finish", "edge", "bend"):
        assert schema["$defs"][words].keys() == motion["$defs"][words].keys()
    assert schema["$defs"]["finish"]["enum"] == motion["$defs"]["finish"]["enum"] == [*props.FINISHES, props.UNSEEN]
    drawn = {material for prop in DRAWN.values() for material in prop["triangles"]}
    assert drawn <= set(props.materials()) and props.materials()["wood_deep"]["color"] == looks["wood"]["deep"]
    text = (ROOT / "docs" / "INTEGRATION.md").read_text(encoding="utf-8")
    for name, look in looks.items():
        dark = look.get("dark", {})
        tones = [look["color"], look.get("deep"), dark.get("color"), dark.get("deep")]
        cells = [", ".join(map(str, tone)) if tone else "–" for tone in tones]
        assert f"| `{name}` | {' | '.join(cells)} | {look['metalness']:g} | {look['roughness']:g} |" in text, name


@pytest.mark.parametrize(
    "kind, words, problem",
    [
        (BAR, {"finish": "gold"}, "finish must be one of steel, wood"),
        (BAR, {"finish": "plain"}, "finish must be one of"),
        (BAR, {"edge": 0.03}, "no more than the prop is thin"),
        (BOX, {"edge": 0}, "rounded by more than 0"),
        (BOX, {"bend": 0.1}, "a box has at, id, kind, size, and may have finish, edge"),
        (RING, {"edge": 0.01}, "a ring has at, id, kind, radius, strap, tube, and may have finish"),
        (BAR, {"bend": 0.02}, "wider than the bar is thick"),
        (BAR, {"bend": 0.5}, "has room between the bar's legs"),
        (POST, {"finish": "tape"}, "tape is a level cylinder"),
    ],
)
def test_a_word_that_does_not_fit_its_prop_is_an_error(kind, words, problem):
    with pytest.raises(ValueError, match=re.escape(problem)):
        props.load({"s": {"props": [{**kind.describe(), **words}]}})


def test_a_ring_hangs_plumb_below_its_strap_and_is_listed_as_written():
    written = {"rings": {"props": [{"id": "ring", "kind": "ring", "at": [-0.25, 3, 0], "strap": 0.5, "radius": 0.104,
                                    "tube": 0.014}]}}  # fmt: skip
    assert props.load(written)["rings"]["ring"] == RING
    assert RING.describe() == {**written["rings"]["props"][0], "at": [-0.25, 3.0, 0.0]}
    low, high = RING.bounds()  # the strap from `at` down, the ring below it in the plane of y and z
    assert np.allclose(low, [-0.264, 3.0 - 0.5 - 0.208 - 0.014, -0.118]) and np.allclose(high, [-0.236, 3.0, 0.118])
    V, F = RING.mesh()
    assert np.allclose(V.min(0), low) and np.allclose(V.max(0), high)
    hanging = RING.hanging()
    assert np.allclose(hanging.centre, [-0.25, 2.396, 0]) and np.isclose(hanging.length, 0.5)
    # its surface: on the tube, inside it, and in the hole of the ring
    assert np.allclose(RING.distance([[-0.25, 2.396, 0.118], [-0.25, 2.292, 0], [-0.25, 2.396, 0]]),
                       [0.0, -0.014, 0.09], atol=1e-9)  # fmt: skip
    assert np.isclose(RING.distance([[-0.25, 2.7, 0.0]]), -0.0015)  # in the strap


def test_a_ring_holds_a_hand_where_its_strap_is_taut_and_turns_with_the_hand():
    along, back = np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0])
    for swing, tilt in ((None, None), ((0.05, -0.03), 0), ((0.04, 0.0), 20), ((-0.1, 0.1), -30)):
        target = RING.target(swing=swing, tilt=tilt)
        assert target.kind == "point"
        drawn = RING.held(target.point, along, back, tilt or 0)
        assert np.isclose(drawn.length, RING.strap)  # taut: the strap's length from `at` to the ring
        assert np.allclose(drawn.turn.T @ drawn.turn, np.eye(3)) and np.isclose(np.linalg.det(drawn.turn), 1)
        assert np.isclose(np.linalg.norm(drawn.centre - target.point), RING.radius)
        # the tube where it is held lies along the hand's line made square to the line to the top
        to_top = (np.array(RING.at) - target.point) / np.linalg.norm(np.array(RING.at) - target.point)
        assert abs(drawn.turn[:, 2] @ to_top) < 1e-9 and drawn.turn[:, 2] @ along > 0.98
        # it leans by `tilt` towards the back of the hand
        side = np.cross(to_top, drawn.turn[:, 2])
        side *= np.sign(side @ back)
        lean = np.degrees(np.arctan2(drawn.turn[:, 1] @ side, drawn.turn[:, 1] @ to_top))
        assert np.isclose(lean, tilt or 0, atol=1e-6)
        assert np.allclose(drawn.distance(drawn.mesh()[0]).max(), 0, atol=2e-3)  # its drawn mesh on its surface
    # pulled 5 mm further from the top the strap would have to stretch by as much
    point = RING.grip()
    assert np.isclose(RING.held(point - [0, 0.005, 0], along, back).length, 0.505)


def test_the_lines_of_a_prop_s_solid_run_through_its_middle_and_along_its_edges():
    ((axis, radius),) = BAR.cores()
    inner = np.linspace(*axis, 5)[1:-1]  # its ends lie on its caps
    assert radius == 0.02 and np.allclose(BAR.distance(inner), -0.02) and np.allclose(np.ptp(axis, axis=0), [1, 0, 0])
    edges = BOX.cores()
    ends = np.concatenate([e for e, _ in edges])
    assert len(edges) == 12 and {r for _, r in edges} == {0.0} and np.allclose(BOX.distance(ends), 0)
    assert len(np.unique(ends.round(9), axis=0)) == 8
    lengths = sorted(round(float(np.linalg.norm(e[1] - e[0])), 9) for e, _ in edges)
    assert lengths == [0.4] * 4 + [0.5] * 4 + [0.6] * 4
    along, back = np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0])
    for ring in (RING.hanging(), RING.held(RING.grip((0.04, 0.0), 20), along, back, 20)):
        (circle, tube), *strap = ring.cores()
        # the middle of the tube, closed, and the strap's edges, as long as the strap is drawn
        assert tube == 0.014 and np.allclose(ring.distance(circle), -0.014) and np.allclose(circle[0], circle[-1])
        assert len(strap) == 12 and ring.distance(np.concatenate([e for e, _ in strap])).max() < 1e-9
        assert np.isclose(max(np.linalg.norm(e[1] - e[0]) for e, _ in strap), ring.length)
    band = Prop("band", "band", (0.0, 2.3, 0.0), anchor="instep_r", length=1.0, longest=2.5, radius=0.006)
    assert band.cores() == []


@pytest.mark.parametrize(
    "options, problem",
    [
        ({"at": 0.1}, "a hold on it takes `swing` and `tilt`"),
        ({"swing": (0.8, 0.0)}, "swung up to its strap's top"),
        ({"tilt": 90}, "leans less than 90 degrees"),
    ],
)
def test_a_hold_on_a_ring_that_cannot_be_is_an_error(options, problem):
    with pytest.raises(ValueError, match=problem):
        RING.target(**options)
    with pytest.raises(ValueError, match="belong to a ring"):
        BAR.target(tilt=10)
    with pytest.raises(ValueError, match="would run through the hand"):
        RING.held(RING.grip(), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))


def test_a_ring_is_listed_as_the_metadata_schema_asks_and_its_files_hold_ring_and_strap_under_its_node():
    schema = json.load(open(ROOT / "schema" / "metadata.schema.json", encoding="utf-8"))
    setups = {**schema["properties"]["setups"], "$defs": schema["$defs"]}
    jsonschema.validate({"rings": {"files": props.files("rings"), "props": [RING.describe()]}}, setups)
    (node,) = props.static_meshes({"ring": RING})
    assert node["name"] == "ring" and node["at"] == RING.at
    assert [c["name"] for c in node["children"]] == ["ring", "strap"]
    ring, strap = node["children"]
    (tube, *_, plain), (band, *_) = ring["surfaces"][0], strap["surfaces"][0]
    assert np.allclose(ring["at"], [0, -0.604, 0]) and np.allclose(tube.mean(0), 0, atol=1e-9) and plain == props.PLAIN
    assert np.isclose(band[:, 1].max(), 0) and np.isclose(band[:, 1].min(), -RING.strap)
    assert [material for *_, material in replace(RING, finish="wood").drawn()] == ["wood", "textile"]


def test_the_swift_of_equipment_is_what_the_realitykit_check_compiles():
    """Every line of Swift under "Equipment" in docs/INTEGRATION.md, in its order, is in tools/rkcheck's Rings.swift
    (comments aside), which the RealityKit check builds and runs."""
    import re

    text = (ROOT / "docs" / "INTEGRATION.md").read_text(encoding="utf-8")
    section = text.split("\n## Equipment\n", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```swift\n(.*?)```", section, re.S)
    assert blocks

    def code(lines):
        return [line.split("//")[0].strip() for line in lines if line.split("//")[0].strip()]

    source = code((ROOT / "tools" / "rkcheck" / "Sources" / "Rings.swift").read_text(encoding="utf-8").splitlines())
    at = 0
    for line in code("\n".join(blocks).splitlines()):
        assert line in source[at:], f"not in Rings.swift (or not in this order): {line}"
        at = source.index(line, at) + 1


TIED = {"id": "bar", "kind": "cylinder", "axis": "x", "radius": 0.014, "length": 1.2, "at": [0.0, 2.3, 0.0]}
BAND = {"id": "band", "kind": "band", "at": [-0.08, 2.29, 0.01], "anchor": "instep_r", "length": 1.0, "longest": 2.5,
        "radius": 0.006}  # fmt: skip


def test_a_band_is_drawn_taut_between_its_ends_and_thins_as_it_stretches():
    band = props.load({"s": {"props": [TIED, BAND]}})["s"]["band"]
    assert band.describe() == BAND and np.allclose(band.bounds(), [BAND["at"], BAND["at"]])
    assert len(band.mesh()[1]) == 0 and np.isinf(band.distance([[0.0, 0.0, 0.0]])).all()  # nothing to sink into
    end = np.array(BAND["at"]) + [0.0, -1.2, 1.6]  # 2 m away
    drawn = band.stretched(end)
    assert drawn.taut and np.isclose(drawn.length, 2.0) and np.isclose(drawn.radius, 0.006 * np.sqrt(0.5))
    V, F = drawn.mesh()
    along = (V - BAND["at"]) @ (end - BAND["at"]) / 2.0
    assert np.isclose(along.min(), 0) and np.isclose(along.max(), 2.0)
    assert np.allclose(np.linalg.norm(V - BAND["at"] - np.outer(along, (end - BAND["at"]) / 2.0), axis=1)[:-2][:16],
                       drawn.radius)  # fmt: skip
    for far in (0.9, 2.6):  # slack, or past its longest: not drawn
        assert not band.stretched(np.array(BAND["at"]) + [0.0, -far, 0.0]).taut
        assert len(band.stretched(np.array(BAND["at"]) + [0.0, -far, 0.0]).mesh()[1]) == 0
    with pytest.raises(ValueError, match="is a band: it holds nothing"):
        band.target()
    (node,) = [n for n in props.static_meshes({"band": band}) if n["name"] == "band"]
    assert node == {"name": "band", "at": tuple(BAND["at"]), "children": []}  # empty: nothing shows where unknown
    schema = json.loads((ROOT / "schema" / "metadata.schema.json").read_text())
    setups = {**schema["properties"]["setups"], "$defs": schema["$defs"]}
    jsonschema.validate({"s": {"files": props.files("s"), "props": [BAND]}}, setups)


@pytest.mark.parametrize(
    "changed, problem",
    [
        ({"longest": 1.0}, "a band stretches (longest > length)"),
        ({"length": 0}, "positive"),
        ({"at": [-0.08, 2.0, 0.3]}, "band band is tied to a box, a cylinder or the floor"),
        ({"anchor": ["instep_r"]}, "ends at an anchor of the body"),
    ],
)
def test_a_band_that_cannot_be_is_an_error_when_its_setup_is_read(changed, problem):
    with pytest.raises(ValueError, match=re.escape(problem)):
        props.load({"s": {"props": [TIED, {**BAND, **changed}]}})


def test_a_band_may_be_tied_to_the_floor():
    band = props.load({"s": {"props": [{**BAND, "at": [0.3, 0.004, 0.2]}]}})["s"]["band"]
    assert band.at == (0.3, 0.004, 0.2)
