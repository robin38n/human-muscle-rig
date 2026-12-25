"""How the skin lies over what is beneath it (pipeline/outline.py)."""

import functools
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pipeline import cover_skin, meshops, outline, rig, subcutis, voxel
from pipeline.paths import BODIES, build_of

from .shapes import box
from .test_shade import _fine

THICK, RADIUS = 0.006, 0.03


def _asked(points):
    return np.full(len(points), THICK), np.full(len(points), RADIUS)


def _rods(radius, apart):
    """Points on two rods side by side, their middles `apart` metres from each other."""
    angle, along = np.meshgrid(np.linspace(0, 2 * np.pi, 90, endpoint=False), np.arange(-0.15, 0.15, 0.003))
    rod = np.stack([radius * np.cos(angle), along, radius * np.sin(angle)], axis=-1).reshape(-1, 3)
    return np.concatenate([rod - [0.2 + apart / 2, 0, 0], rod - [0.2 - apart / 2, 0, 0]])


def _height(over, x):
    """How high the skin lies at y = 0 over a place across the rods."""
    z = np.arange(0.0, 0.08, 0.0001)
    return z[np.flatnonzero(over(np.stack([np.full(len(z), x), np.zeros(len(z)), z], axis=1)) <= 0)[-1]]


def test_the_skin_lies_at_its_thickness_and_crosses_a_furrow_as_a_ball_does():
    a = 0.02
    over = outline._Over(_rods(a, 2 * a), _asked)
    assert _height(over, -0.2 - a) == pytest.approx(a + THICK, abs=0.0004)  # on the ridge of a rod
    # the ball touches both: its centre lies a + t + r from the middle of either
    across = np.sqrt((a + THICK + RADIUS) ** 2 - a**2) - RADIUS
    assert _height(over, -0.2) == pytest.approx(across, abs=0.0015)
    assert across < a + THICK - 0.003  # so that the furrow still shows


def test_a_ball_that_fits_between_two_limbs_leaves_them_apart():
    over = outline._Over(_rods(0.02, 0.14), _asked)
    assert over(np.array([[-0.2, 0.0, 0.0]]))[0] > 0.02


def test_the_deeper_what_lies_beneath_the_softer_it_shows_and_the_long_forms_stay():
    n, step = 80, 0.003
    x, y = np.meshgrid(np.arange(-n, n + 1) * step, np.arange(n) * step, indexing="ij")
    at = np.arange(x.size).reshape(x.shape)
    a, b, c, d = (s.ravel() for s in (at[:-1, :-1], at[1:, :-1], at[:-1, 1:], at[1:, 1:]))
    F = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    fine, long = 0.001 * np.cos(2 * np.pi * x / 0.024), 0.004 * np.cos(2 * np.pi * x / 0.48)
    V = np.stack([x, y, fine + long], axis=-1).reshape(-1, 3)
    mirror = at[::-1].ravel()
    names = [name for ends in outline.ALONG for name in ends] + [joint for joint, *_ in outline.HOLLOWS.values()]
    # none of them near
    far_from = SimpleNamespace(positions=np.arange(3 * len(names)).reshape(-1, 3) + 9.0, index=names.index)

    def left(depth):
        diffuse = functools.partial(cover_skin._diffuse, V, F)
        out = outline.softened(V, np.full(len(V), depth), np.ones(len(V)), mirror, far_from, diffuse)
        middle = out.reshape(*x.shape, 3)[:, n // 2, 2]
        line = np.arange(-n, n + 1) * step
        waves = np.stack([np.cos(2 * np.pi * line / 0.024), np.cos(2 * np.pi * line / 0.48), np.ones(len(line))], 1)
        return np.linalg.lstsq(waves, middle, rcond=None)[0][:2] / [0.001, 0.004]

    (thin, whole), (thick, still) = left(0.003), left(0.012)
    assert thick < 0.3 * thin < 0.3 and min(whole, still) > 0.8


def test_the_skin_stays_where_head_hands_and_feet_begin_and_goes_part_of_the_way_at_a_joint():
    places = {"thigh_r": (-0.1, 0.9, 0), "shin_r": (-0.1, 0.5, 0), "foot_r": (-0.1, 0.05, 0)}
    places |= {"upper_arm_r": (-0.25, 1.35, 0), "forearm_r": (-0.3, 1.1, 0), "hand_r": (-0.3, 0.85, 0)}
    places |= {"spine_02": (0, 1.12, 0.09), "pelvis": (0, 0.98, 0)}
    skeleton = SimpleNamespace(positions=np.array(list(places.values())), index=list(places).index)

    grid = voxel.Grid.around([-0.4, 0.0, -0.1], [0.0, 1.7, 0.2], 0.02, pad=0)
    limb = np.zeros(grid.shape, int)
    limb[grid.centers(0) < -0.2] = 1
    limb[:, grid.centers(1) < 0.85] = np.where(limb[:, grid.centers(1) < 0.85] == 1, 1, 2)
    cuts = {"head": (1.4, True, None), "hand": (0.8, False, None), "foot": (0.05, False, None)}
    way = outline.share(grid, limb, cuts, skeleton, (0.82, 0.95, 0.0))

    def there(*point):
        return way[tuple(np.round(grid.index(np.array(point))).astype(int))]

    assert there(-0.05, 1.18, 0.15) == 1 and there(-0.05, 1.5, 0.1) == 0
    assert there(-0.3, 0.7, 0.0) == 0 and there(-0.1, 0.67, 0.15) == 1  # the hand's height, on the arm alone
    assert there(-0.1, 0.9, 0.02) == pytest.approx(outline.HOLLOWS["groin"][2], abs=0.02)
    assert there(-0.11, 1.13, 0.03) == pytest.approx(outline.HOLLOWS["flank"][2], abs=0.02)
    assert there(-0.1, 0.5, 0.05) == pytest.approx(outline.BENDS["shin_r"][0], abs=0.02)
    assert there(-0.08, 0.80, -0.06) < outline.HOLLOWS["seat"][2] + 0.02
    assert there(-0.01, 1.01, -0.06) == pytest.approx(outline.HOLLOWS["sacrum"][2], abs=0.02)
    assert there(-0.01, 0.93, -0.08) < 0.02 < 0.5 < there(-0.07, 0.93, -0.09)  # the buttocks' cleft is the source's


def test_what_ends_at_the_arm_runs_out_softly_towards_the_trunk():
    """Where it stopped within 8 mm the skin stood off the back in a flap, 4 mm high."""
    arm = np.zeros((60, 6, 6), bool)
    arm[30:] = True
    eased = outline._about(arm, 6)[:, 3, 3]
    assert (np.diff(eased) > -1e-6).all() and np.isclose(eased[[29, 30]].mean(), 0.5, atol=0.06)
    assert eased[15] < 0.03 and 0.1 < eased[24] < 0.25 and eased[45] > 0.97


def test_the_skin_over_a_raised_arm_lies_on_what_is_beneath_and_crosses_the_armpit_as_a_ball_does():
    shoulder, turn = np.array([-0.14, 0.44, 0.0]), {"abduction": np.array([0.0, 0.0, -1.0])}
    names = ["trunk", "upper_arm_r", "forearm_r", "upper_arm_l", "forearm_l", "neck_01"]
    places = [(0, 0.3, 0), shoulder, shoulder - [0, 0.3, 0], shoulder * [-1, 1, 1], shoulder * [-1, 1, 1] - [0, 0.3, 0]]
    places.append((0, 0.5, 0))
    axes = {name: {} for name in names} | {"upper_arm_r": turn, "upper_arm_l": {"abduction": -turn["abduction"]}}
    sk = rig.Skeleton(names, [-1, 0, 1, 0, 3, 0], np.array(places, float), axes, {}, np.array([0, 3, 4, 1, 2, 5]), {})
    (V, F), (A, G) = box((-0.10, 0.05, -0.08), (0.10, 0.49, 0.08)), box((-0.16, 0.14, -0.08), (-0.12, 0.45, 0.08))
    neck = box((-0.04, 0.49, -0.04), (0.04, 0.66, 0.04))
    P, faces = _fine(*meshops.merge([(V, F), (A, G), (A * [-1, 1, 1], G[:, [0, 2, 1]]), neck]))
    joints = np.where(P[:, [0]] < -0.11, 1, np.where(P[:, [0]] > 0.11, 3, np.where(P[:, [1]] > 0.495, 5, 0)))
    layer = SimpleNamespace(V=P, F=faces, joints=joints, weights=np.ones((len(P), 1)))
    model, W = SimpleNamespace(skeleton=sk, layers={"muscles": layer}), np.eye(6)[joints[:, 0]]
    skin = outline.Raised(model, {"upper_arm": {"abduction": 90}}, P, faces, W, np.full(len(P), THICK))

    def off(*point):
        return skin(np.array([point]))[0][0]

    assert abs(off(-0.10 - THICK, 0.24, 0.0)) < 0.002  # on the flank, far from the arm
    assert abs(off(-0.27, 0.42 - THICK, 0.0)) < 0.002  # and under the arm, which was beside the flank at rest
    # in the corner of the two it is as far from either as a ball leaves it that touches both
    out = THICK + outline.RAISED * (1 - np.sqrt(0.5))
    assert abs(off(-0.10 - out, 0.42 - out, 0.0)) < 0.004 and off(-0.105 - THICK, 0.415 - THICK, 0.0) < -0.01
    assert np.allclose(skin(np.array([[-0.11, 0.24, 0.0]]))[1][0], [-1, 0, 0], atol=0.05)
    # over the shoulder it spans the step from the arm up to the trunk: 10 mm over the one and 20 beside the other, and
    # what lies there on the arm, 25 mm under it, is drawn out and not on into the arm
    assert off(-0.12, 0.47, -0.045) < -0.005
    assert skin(np.array([[-0.108, 0.46 + THICK / 2, -0.045]]))[1][0] @ [-1, 1, 0] > 1
    # the neck keeps the skin it is given, and no web goes over from it to the arm: the corner at its foot is rounded
    assert abs(off(-0.04, 0.57, 0.0)) < 0.002
    assert off(-0.042, 0.492 + THICK, 0.0) < 0 < 0.004 < off(-0.05, 0.50 + THICK, 0.0)
    # it counts in the armpit and round that step alone, not farther down, nor up on the neck
    places = np.array([[-0.13, 0.38, 0.0], [-0.12, 0.47, -0.045], [-0.13, 0.19, 0.0], [-0.05, 0.60, 0.0]])
    assert (skin(places)[2] > 0.5).tolist() == [True, True, False, False]
    # what of the skin stands off all that is in the model, as her breasts do, carries it as that does
    side = (P[:, 0] == -0.10) & (np.abs(P[:, 2]) < 0.045) & (np.abs(P[:, 1] - 0.22) < 0.06)
    stands, besides = P - [0.03, 0, 0] * side[:, None], faces[side[faces].all(axis=1)]
    thick = np.full(len(P), THICK)
    over = outline.Raised(model, {"upper_arm": {"abduction": 90}}, stands, faces, W, thick, besides)
    assert len(besides) and abs(over(np.array([[-0.13, 0.22, 0.0]]))[0][0]) < 0.002


def test_a_posed_skin_is_what_a_ball_sees_that_rolls_over_it():
    trunk, arm = box((-0.10, 0.0, -0.05), (0.10, 0.30, 0.05)), box((-0.30, 0.16, -0.05), (-0.09, 0.24, 0.05))
    P, F = _fine(*meshops.merge([trunk, arm]))  # an arm held out to the side, whose root passes into the trunk
    near = P[P[:, 0] < -0.02]
    skin, beside = (
        outline.Filled(P, F, near),
        outline.Filled(P, F, near, np.array([-0.10, 0.20, 0.0]), np.array([0.0, 0.4, 0.0])),
    )

    def off(filled, *point):
        return filled(np.array([point]))[0][0]

    for filled in (skin, beside):
        assert abs(off(filled, -0.10, 0.04, 0.0)) < 0.002 and abs(off(filled, -0.27, 0.24, 0.0)) < 0.002
        assert abs(off(filled, -0.11, 0.05, 0.0) - 0.01) < 0.004  # known outside of it as well
        assert np.allclose(filled(np.array([[-0.104, 0.04, 0.0]]))[1][0], [-1, 0, 0], atol=0.05)
        assert off(filled, -0.095, 0.20, 0.0) < -0.015  # what of the arm lies within the trunk is no surface

    def corner(ball):
        """Where a ball lies nearest to the corner under the arm that touches both."""
        return -0.10 - ball * (1 - np.sqrt(0.5)), 0.16 - ball * (1 - np.sqrt(0.5)), 0.0

    assert abs(off(skin, *corner(outline.BALL))) < 0.002 and abs(off(beside, *corner(outline.WIDER))) < 0.004
    assert off(skin, *corner(outline.WIDER)) > 0.008


# what stands between skin and muscles beyond skin and fat, metres at most on the mean of a segment. As BodyParts3D has
# its skin it was 9 mm on his upper arm and back, 5 on his lower leg: he looked as if he wore a padded jacket. Hers is
# brought to women's girths, which take 5 mm more on her thigh, 51 cm round at its middle
RING = {"male": 0.0025, "female": 0.006}


@pytest.mark.parametrize("body", BODIES)
def test_the_skin_stands_off_what_is_beneath_by_what_was_measured(body):
    folder = build_of(body)
    if not (folder / "cover.pkl").exists() or not (folder / "model.pkl").exists():
        pytest.skip(f"build the {body} body first")
    m, over = (pickle.loads((folder / name).read_bytes()) for name in ("model.pkl", "cover.pkl"))
    skin, sk = over.layers["skin"], m.skeleton
    V, F = skin.V.astype(np.float64), skin.F.astype(np.int64)
    at, area = V[F].mean(axis=1), meshops.face_areas(V, F)
    layers = [(layer.V.astype(np.float64), layer.F.astype(np.int64)) for layer in m.layers.values()]
    off = cKDTree(np.concatenate([meshops.surface_points(P, faces, 0.003)[0] for P, faces in layers])).query(at)[0]
    spec = subcutis.load(body)
    assert spec["close"][body] == 1  # the numbers below are those of a skin that lies as close as measured
    reach = {end: cuff + 0.03 for end, cuff in outline.CUFFS.items()}  # the finer skin begins above wrist and ankle
    reach |= {joint[:-2]: bend[2] for joint, bend in outline.BENDS.items()}
    for name, (joint, end) in subcutis.LIMBS.items():
        start, stop = (sk.positions[sk.index(f"{j}_r")] for j in (joint, end))
        way = stop - start
        along = (at - start) @ way / (way @ way)
        # of what lies beside it, the hip beside the forearm, the hand beside the thigh, only the limb's own skin
        root = next(j for j in ("upper_arm_r", "thigh_r") if sk.index(f"{joint}_r") in sk.below(sk.index(j)))
        limb = [h for j in sk.below(sk.index(root)) for h in (j, *sk.helpers(j))]
        own = (np.isin(skin.joints, limb) * skin.weights).sum(axis=1)[F].mean(axis=1) > 0.5
        # and where the skin goes all the way: not at a bend, where what fills it is not in the model, nor towards hand
        # and foot, whose skin is the source's; on her forearm the two leave nothing between them
        near, far = (reach.get(j, 0) / np.linalg.norm(way) for j in (joint, end))
        here = (along > max(0.35, near)) & (along < min(0.75, 1 - far)) & own
        if name == "forearm" and here.sum() < 100:
            continue
        asked = (spec["skin"][name] + subcutis.literature_fat(name, body)) / 1000
        found = np.average(off[here], weights=area[here])
        assert asked - 0.002 < found < asked + RING[body], (name, round(found * 1000, 1), round(asked * 1000, 1))
