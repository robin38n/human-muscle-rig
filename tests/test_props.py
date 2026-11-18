import json

import jsonschema
import numpy as np
import pytest

from pipeline import props
from pipeline.paths import ROOT
from pipeline.props import Prop

BAR = Prop("bar", "cylinder", (0.0, 2.0, 0.1), axis="x", radius=0.02, length=1.0)
POST = Prop("post", "cylinder", (0.5, 1.0, 0.0), axis="y", radius=0.05, length=2.0)
BOX = Prop("box", "box", (0.0, 0.25, 0.0), size=(0.4, 0.5, 0.6))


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
        ({"id": "a", "kind": "sphere", "radius": 1, "at": [0, 0, 0]}, "must be a box or a cylinder"),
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
        assert np.allclose(mesh["V"].max(0) - mesh["V"].min(0), 2 * prop.half)
        assert np.allclose(mesh["V"].min(0) + mesh["V"].max(0), 0)
        assert np.allclose(np.linalg.norm(mesh["N"], axis=1), 1)
        assert (np.einsum("ij,ij->i", mesh["N"], mesh["V"]) > -1e-9).all()  # a convex prop: normals point away
