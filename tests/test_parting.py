import functools
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

from pipeline import meshops, parting, voxel

from .shapes import box, with_blender
from .test_shade import _fine

H = 0.002
SHOULDER, ELBOW = np.array([-0.15, 0.40, 0.0]), np.array([-0.15, 0.10, 0.0])


def touching():
    grid = voxel.Grid.around([-0.21, 0.08, -0.05], [-0.04, 0.42, 0.05], H, pad=0)
    blocks = {
        "humerus": ((-0.16, 0.08, -0.008), (-0.144, 0.42, 0.008)),
        "triceps_long": ((-0.18, 0.08, -0.03), (-0.12, 0.42, 0.0)),
        "biceps_brachii_short": ((-0.18, 0.08, 0.0), (-0.12, 0.42, 0.03)),
        "latissimus_dorsi": ((-0.12, 0.08, -0.03), (-0.08, 0.42, 0.03)),
        "ribs": ((-0.08, 0.08, -0.03), (-0.06, 0.42, 0.03)),
    }
    index = {sid: k for k, sid in enumerate([*blocks, *(sid for sid in parting.ARM if sid not in blocks)], start=1)}
    at = np.stack(np.meshgrid(*(grid.centers(a) for a in range(3)), indexing="ij"), axis=-1)
    label = np.zeros(grid.shape, np.uint16)
    for sid in reversed(blocks):
        label[((at > blocks[sid][0]) & (at < blocks[sid][1])).all(axis=-1)] = index[sid]
    bones = ("humerus", "ribs")
    part = np.where(np.isin(label, [index[sid] for sid in bones]), label, 0)
    body = SimpleNamespace(grid=grid, label=label, part=part, parts=[(sid, sid) for sid in bones], index=index)
    return body, {sid: [(sid, *_fine(*box(*corners), rounds=5))] for sid, corners in blocks.items()}


def apart(body, height):
    row = round(body.grid.index([0, height, 0])[1])
    label = body.label[:, row]
    arm = np.isin(label, [body.index[sid] for sid in body.index if sid in parting.ARM])
    return (ndimage.distance_transform_edt(~arm)[(label > 0) & ~arm]).min() * body.grid.h


LENGTH = SHOULDER[1] - ELBOW[1]
UNDER, ABOVE = SHOULDER[1] - 0.5 * LENGTH, SHOULDER[1] - 0.2 * LENGTH


@functools.cache
def parted():
    body, meshes = touching()
    before = apart(body, UNDER)
    return body, meshes, parting.Parted(body, SHOULDER, ELBOW).moved(meshes, lambda *_: None), before


def _parted_by_scipy(label, own, depth, gives, lack, way, turns, side, reach, far, h, shape, first, out):
    read = functools.partial(ndimage.map_coordinates, order=1, mode="nearest")
    deep = np.clip(1 - np.maximum(side * depth, 0) / reach, 0, 1)
    moves = (np.abs(depth) < far) & (lack[None] * gives * deep**2 > 0)
    at = np.argwhere(moves).astype(np.float64)
    source = at.copy()
    for _ in range(turns):
        place = source.T
        near = np.clip(1 - np.maximum(side * read(depth, place), 0) / reach, 0, 1)
        much = read(lack, place[1:]) * read(gives, place) * near**2
        source[:] = at - side * much[:, None] * np.stack([read(along, place) for along in way], axis=1) / h
    came = tuple(np.clip(np.rint(source).astype(int), 0, np.array(shape) - 1).T)
    whole = np.where(own, label, 0)
    whole[tuple(at.astype(int).T)] = np.where(own[came], label[came], 0)
    out[:] = whole.ravel()[first : first + out.size].reshape(out.shape)


def test_the_labels_part_as_scipy_follows_them_back(monkeypatch):
    def labels():
        body, _ = touching()
        before = body.label.copy()
        parting.Parted(body, SHOULDER, ELBOW)
        return body.label, (body.label != before).sum()

    fast, moved = labels()
    monkeypatch.setattr(parting, "native", SimpleNamespace(compiled=lambda *_: _parted_by_scipy))
    assert np.array_equal(fast, labels()[0]) and moved > 1000


def _crosses_itself(V, F):
    tree = meshops.triangle_tree(V, F)
    a, b = F[np.asarray(tree.overlap(tree), dtype=np.int64).reshape(-1, 2)].transpose(1, 0, 2)
    return not (a[:, :, None] == b[:, None, :]).any(axis=(1, 2)).all()


@with_blender
def test_arm_and_flank_give_way_to_each_other_under_the_fold_and_not_above_it():
    body, meshes, out, before = parted()
    assert before <= H + 1e-9
    assert apart(body, UNDER) > 2 * parting.ROOM - 2 * H and apart(body, ABOVE) <= H + 1e-9

    def moved(sid):
        return out[sid][0][1] - meshes[sid][0][1]

    for sid in ("humerus", "ribs"):
        assert not moved(sid).any(), sid
    for sid, way in (("triceps_long", -1), ("biceps_brachii_short", -1), ("latissimus_dorsi", 1)):
        V, _ = meshes[sid][0][1:]
        by = moved(sid)
        face = (np.abs(V[:, 0] + 0.12) < 1e-6) & (np.abs(V[:, 1] - UNDER) < 0.03) & (np.abs(V[:, 2]) < 0.02)
        assert face.any() and np.allclose(way * by[face, 0], parting.ROOM, atol=0.0012), sid
        assert np.abs(by[V[:, 1] > ABOVE]).max() < 1e-4
        assert np.linalg.norm(by, axis=1).max() < 2 * parting.ROOM
        assert not _crosses_itself(*out[sid][0][1:]), sid


def test_what_lies_deeper_moves_less():
    _, meshes, out, _ = parted()
    V, W = meshes["latissimus_dorsi"][0][1], out["latissimus_dorsi"][0][1]
    level = np.abs(V[:, 1] - 0.25) < 0.02
    by = [np.abs((W - V)[level & (np.abs(V[:, 0] - x) < 1e-6), 0]).mean() for x in (-0.12, -0.11, -0.10, -0.08)]
    assert by[0] > by[1] > by[2] >= by[3] and by[3] < 1e-5
