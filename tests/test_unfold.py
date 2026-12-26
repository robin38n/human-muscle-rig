"""The skin of the armpit evened out as a raised arm shows it (pipeline/unfold.py)."""

import functools
import re

import numpy as np

from pipeline import lite, meshops, rig, unfold, voxel

from .shapes import needs_cover, with_blender

pytestmark = needs_cover

H = 0.006
SHOULDER, ELBOW, SLIT, END = (-0.18, 0.44), (-0.18, 0.14), -0.15, 0.36  # x and y; the slit's x and its upper end


def skeleton():
    names = ["trunk", "upper_arm_r", "forearm_r", "upper_arm_l", "forearm_l", "neck_01"]
    positions = [(0, 0.3, 0), (*SHOULDER, 0), (*ELBOW, 0), (-SHOULDER[0], SHOULDER[1], 0), (-ELBOW[0], ELBOW[1], 0)]
    positions.append((0, 0.5, 0))
    axes = {name: {} for name in names} | {
        "upper_arm_r": {"abduction": np.array([0.0, 0.0, -1.0])},
        "upper_arm_l": {"abduction": np.array([0.0, 0.0, 1.0])},
    }
    parents, mirror, chains = [-1, 0, 1, 0, 3, 0], np.array([0, 3, 4, 1, 2, 5]), {"neck": ["neck_01"]}
    return rig.Skeleton(names, parents, np.array(positions, float), axes, chains, mirror, {})


def body():
    """A trunk with an arm against either flank, parted by a slit cut flat: its skin and the weights of its points."""
    grid = voxel.Grid.around([-0.23, 0.05, -0.06], [0.23, 0.50, 0.06], H, pad=3)
    x, y, z = (grid.centers(a) for a in range(3))
    across, along, deep = np.abs(x)[:, None, None], y[None, :, None], z[None, None]
    solid = (across < 0.22) & (along > 0.06) & (along < 0.49) & (np.abs(deep) < 0.05)
    solid &= ~((np.abs(across + SLIT) < 0.004) & (along < END))
    V, F = meshops.symmetrize_x(*voxel.mesh(voxel.sdf(solid, H, 0.8), grid))
    arm = (np.abs(V[:, 0]) > -SLIT).astype(float)
    half = np.clip((V[:, 1] - END + 0.01) / 0.05, 0, 1) * np.clip(
        1 - (np.abs(np.abs(V[:, 0]) + SLIT) - 0.005) / 0.05, 0, 1
    )
    share = arm * (1 - half) + 0.5 * half
    share *= np.clip((0.49 - V[:, 1]) / 0.05, 0, 1)
    W = np.zeros((len(V), 6))
    W[np.arange(len(V)), np.where(V[:, 0] <= 0, 1, 3)] = share
    W[:, 0] = 1 - share
    return V, F, W


@functools.cache
def evened():
    V, F, W = body()
    said = []
    before = unfold.poses
    unfold.poses = lambda: [{"upper_arm": {"abduction": a}} for a in (60, 100, 140)]
    try:
        model = type("Model", (), {"skeleton": skeleton()})
        out = unfold.evened(V, F, W, lite.mirror_map(V), model, lambda P: np.full(len(P), 0.02), 0.002, said.append)
    finally:
        unfold.poses = before
    return V, F, out, said[0]


@with_blender
def test_the_opened_fold_is_more_even_and_nothing_crosses_at_rest():
    V, F, out, said = evened()
    rough, smooth = map(float, re.search(r"by ([\d.]+) mm before, ([\d.]+) after", said).groups())
    assert smooth < 0.8 * rough, said
    assert not len(meshops.crossing(out, F))


@with_blender
def test_only_the_skin_round_the_fold_moves_and_alike_on_both_sides():
    V, _, out, _ = evened()
    by = np.linalg.norm(out - V, axis=1)
    away = np.hypot(np.abs(V[:, 0]) + SLIT, np.maximum(V[:, 1] - END, 0))
    assert by.max() > 0.0005 and by[away > unfold.FULL + unfold.OUT + 0.01].max() < 1e-9
    mirror = lite.mirror_map(V)
    assert np.allclose(out[mirror] * [-1, 1, 1], out, atol=1e-9)


@with_blender
def test_the_two_sides_of_the_fold_stay_apart():
    _, F, out, _ = evened()
    N, tree = meshops.vertex_normals(out, F), meshops.triangle_tree(out, F)
    within = np.flatnonzero((np.abs(out[:, 0] - SLIT) < 0.008) & (out[:, 1] < END - 0.03) & (np.abs(out[:, 2]) < 0.03))
    within = within[np.abs(N[within, 0]) > 0.8]
    gaps = [tree.ray_cast(out[k] + 1e-5 * N[k], N[k], 0.03)[3] for k in within]
    assert len(gaps) > 50 and min(gap for gap in gaps if gap is not None) > unfold.APART


def test_only_the_light_of_what_is_hidden_at_rest_changes(monkeypatch):
    """What the light is for shows on the real skin (tests/test_cover.py)."""
    V, F, W = body()
    N, sk = meshops.vertex_normals(V, F), skeleton()
    monkeypatch.setattr(unfold, "poses", lambda: [{"upper_arm": {"abduction": a}} for a in (100, 130, 150)])
    hidden = (np.abs(np.abs(V[:, 0]) + SLIT) < 0.008) & (V[:, 1] < END + 0.004) & (np.abs(V[:, 2]) < 0.045)

    def turned(seen):
        lit = unfold.lit(V, F, N, W, seen, sk)
        assert np.allclose(np.linalg.norm(lit, axis=1), 1)
        return np.degrees(np.arccos(np.clip((lit * N).sum(axis=1), -1, 1)))

    by = turned(np.where(hidden, 0.0, 1.0))
    away = np.linalg.norm(V - [*SHOULDER, 0], axis=1) > unfold.REACHES + H
    assert by[away | (V[:, 0] > 0)].max() < 1e-3  # the other side is made its mirror image after
    here = ~away & (V[:, 0] < 0)
    assert by[here & hidden].max() > 10 and np.median(by[here & ~hidden]) < 1
    assert turned(np.ones(len(V)))[here].max() < by[here].max()  # in sight at rest each keeps more of its own


def test_what_the_neck_moves_keeps_its_own_light(monkeypatch):
    """The skin of a plain head ends on that of the neck, and none of the poses bends it."""
    V, F, W = body()
    W = 0.7 * W
    W[:, 5] = 0.3
    N = meshops.vertex_normals(V, F)
    monkeypatch.setattr(unfold, "poses", lambda: [{"upper_arm": {"abduction": a}} for a in (100, 130, 150)])
    lit = unfold.lit(V, F, N, W, np.zeros(len(V)), skeleton())
    by = np.degrees(np.arccos(np.clip((lit * N).sum(axis=1), -1, 1)))
    assert np.quantile(by, 0.99) < 2  # 42 where the neck has no share


@with_blender
def test_what_faces_no_other_skin_under_the_arm_stays_as_it_is():
    V, F = meshops.symmetrize_x(*voxel_box())
    out = unfold.evened(
        V, F, np.ones((len(V), 1)), lite.mirror_map(V), type("M", (), {"skeleton": skeleton()}), None, 0.0
    )
    assert out is V


def voxel_box():
    grid = voxel.Grid.around([-0.1, 0.05, -0.06], [0.1, 0.50, 0.06], 0.01, pad=3)
    x, y, z = (grid.centers(a) for a in range(3))
    solid = (
        (np.abs(x)[:, None, None] < 0.09) & ((y > 0.06) & (y < 0.49))[None, :, None] & (np.abs(z) < 0.05)[None, None]
    )
    return voxel.mesh(voxel.sdf(solid, 0.01, 0.8), grid)
