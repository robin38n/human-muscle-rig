"""What lies in which file of a release (pipeline/pack.py)."""

from types import SimpleNamespace

import numpy as np

from pipeline import catalog, model, pack


def layer(name, cells):
    """A layer with a face of three points for each cell, the points numbered along x."""
    count = 3 * len(cells)
    V = np.arange(count, dtype=np.float32)[:, None] * [1, 0, 0]
    zeros = np.zeros((count, 4))
    cell = np.repeat(np.array(cells, np.uint16), 3)
    F = np.arange(count, dtype=np.uint32).reshape(-1, 3)
    return model.Layer(name, V, V, V[:, :2], zeros, zeros, F, cell, V[:, 0])


def whole():
    """(the full model with a face, the smooth head, what covers both), of a few structures."""
    known = {s.id: s for s in catalog.load()}
    ids = ["masseter", "biceps_brachii_long", "mandible", "upper_teeth", "eyeball", "skin", "lips"]
    found = {sid: model.Instance(sid, known[sid], known[sid].cell, "m") for sid in ids}
    cell = {sid: i.cell for sid, i in found.items()}
    full = model.Model(None, {
        "muscles": layer("muscles", [cell["masseter"], cell["biceps_brachii_long"], cell["masseter"]]),
        "bones": layer("bones", [cell["mandible"], cell["upper_teeth"]]),
        "shell": layer("shell", [cell["eyeball"]]),
    }, [found[sid] for sid in ids[:5]])  # fmt: skip
    head = SimpleNamespace(layers={"head": layer("head", [480]), "head_skin": layer("head_skin", [cell["skin"]])})
    cover = SimpleNamespace(skeleton=None, layers={"skin": layer("skin", [cell["skin"], cell["lips"]])})
    return full, head, cover, cell


def places(m):
    """{layer: the places of its faces' first corners along x}."""
    return {name: la.V[la.F[:, 0], 0].tolist() for name, la in m.layers.items()}


def test_the_face_goes_into_parts_of_its_own_and_the_smooth_head_into_its_place():
    full, head, cover, cell = whole()
    assert [i.id for i in pack.of_face(full.instances)] == ["masseter", "upper_teeth", "eyeball"]
    figure, face = pack.figure(full, head), pack.face(full)
    assert places(figure) == {"muscles": [3.0], "bones": [0.0], "shell": [0.0]}
    assert figure.layers["shell"].cell.tolist() == [480] * 3 and figure.layers["shell"].name == "shell"
    assert places(face) == {"face_muscles": [0.0, 6.0], "face_bones": [3.0], "face_shell": [0.0]}
    assert set(face.layers["face_bones"].cell.tolist()) == {cell["upper_teeth"]}
    for m in (figure, face):  # every point is one of a face
        assert all(la.F.max() == len(la.V) - 1 for la in m.layers.values())


def test_the_cover_has_the_smooth_head_s_skin_and_the_complete_model_all_but_that_head():
    full, head, cover, _ = whole()
    assert list(pack.over(cover, head).layers) == ["skin", "head_skin"]
    complete = pack.complete(full, cover)
    assert places(complete) == places(full) | {"skin": [0.0, 3.0]}


def test_the_smooth_head_stands_for_no_part_of_the_neck():
    gone = catalog.of_a_face()
    assert {"masseter", "tongue", "eyeball", "auricle", "skin_head", "hair", "subcutaneous_fat_head"} <= gone
    assert gone.isdisjoint({"sternocleidomastoid", "skull", "mandible", "skin", "subcutaneous_fat_neck", "head"})


def test_no_joint_is_there_for_the_cover_or_the_face_alone(m):
    """So that an app that loads neither poses no joint for them."""
    parents, needed = m.skeleton.parents, np.zeros(len(m.skeleton.names), bool)
    face = [i.cell for i in pack.of_face(m.instances)]
    for own in m.layers.values():
        needed[own.joints[(own.weights > 0) & ~np.isin(own.cell, face)[:, None]]] = True
    for j in range(len(parents) - 1, 0, -1):  # and what carries one that is
        needed[parents[j]] |= needed[j]
    assert needed.all(), [name for name, there in zip(m.skeleton.names, needed) if not there]
