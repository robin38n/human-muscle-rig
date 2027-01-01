import pickle

import numpy as np
import pytest

from pipeline import limits, pose, rig, shape
from pipeline.paths import BODIES, build_of
from pipeline.tree import Surface

BENDS = range(0, 151, 15)


@pytest.fixture(scope="module", params=BODIES)
def built(request):
    stored = build_of(request.param) / "model.pkl"
    if not stored.exists():
        pytest.skip("build the model first")
    return pickle.loads(stored.read_bytes())


def part(m, name):
    (cell,) = (i.cell for i in m.instances if i.structure.id == name and i.side == "r")
    layer = next(layer for layer in m.layers.values() if (layer.cell == cell).any())
    own = np.flatnonzero(layer.cell == cell)
    F = layer.F[layer.cell[layer.F[:, 0]] == cell]
    return layer.V[own].astype(float), layer.joints[own], layer.weights[own], np.searchsorted(own, F)


def test_what_is_worked_out_before_the_hand_over_counts_the_kneecap_to_the_shin(built):
    sk, key = built.skeleton, ("patella", "patella")
    knee, shin = sk.index("kneecap_r"), sk.index("shin_r")
    own, fixed = (rig.bone_weights(sk, {"patella": [("patella", None, None)]}, gliding=g)[key] for g in (True, False))
    assert own[knee] == fixed[shin] == own.sum() == fixed.sum() == 1
    keys = shape.map_of(sk, {"spine_01": None, "thigh": None, "shin": None})
    assert keys[knee] == keys[shin] == "shin"


def seen_from(joint, m, **turns):
    M = pose.matrices(m.skeleton, {"shin": turns})
    return np.linalg.inv(M[m.skeleton.index(joint)]) @ M


def turned(m, **turns):
    R = seen_from("thigh_r", m, **turns)[m.skeleton.index("kneecap_r"), :3, :3]
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def test_the_kneecap_turns_as_far_as_measured_in_people(built):
    assert 50 <= turned(built, flexion=90) <= 66
    assert abs(turned(built, flexion=135) - 87) < 5


def test_the_kneecap_glides_on_the_thigh_bone(built):
    V, joints, weights, F = part(built, "patella")
    P = np.concatenate([V, V[F].mean(axis=1)])
    femur = part(built, "femur")
    bone, k = Surface(femur[0], femur[3]), built.skeleton.index("kneecap_r")
    assert (joints[:, 0] == k).all() and np.allclose(weights[:, 0], 1)
    for bend in BENDS:
        M = seen_from("thigh_r", built, flexion=bend)[k]
        _, _, off, height = bone.nearest(P @ M[:3, :3].T + M[:3, 3])
        least = np.where(height < 0, -off, off).min() * 1000
        assert -2.5 < least < 5.5, f"{least:.1f} mm off the thigh bone at {bend} degrees"


HANGS_ON = {"femur": "thigh_r", "patella": "kneecap_r", "tibia": "shin_r", "fibula": "shin_r"}


def least_gap(m, one, other, bend, turn=0):
    M, placed, least = seen_from("thigh_r", m, flexion=bend, rotation=turn), [], []
    for bone in (one, other):
        V, _, _, F = part(m, bone)
        at = M[m.skeleton.index(HANGS_ON[bone])]
        placed.append((V @ at[:3, :3].T + at[:3, 3], F))
    for (V, faces), (P, own) in (placed, placed[::-1]):
        _, _, off, height = Surface(V, faces).nearest(np.concatenate([P, P[own].mean(axis=1)]))
        least.append(np.where(height < 0, -off, off).min())
    return min(least) * 1000


def test_the_tip_of_the_kneecap_slides_over_the_edge_of_the_shin_bone_and_not_into_it(built):
    for bend in (*BENDS, 158):
        least = least_gap(built, "patella", "tibia", bend)
        assert least > -3, f"{least:.1f} mm between kneecap and shin bone at {bend} degrees"


def test_the_thigh_bone_rolls_on_the_shin_and_does_not_sink_into_it(built):
    for bend in range(20, 151, 10):
        least = least_gap(built, "femur", "tibia", bend)
        assert 1.5 < least < 5, f"{least:.1f} mm between thigh bone and shin bone at {bend} degrees"
    for bone in ("tibia", "fibula"):
        assert least_gap(built, "femur", bone, 158) > -0.5


def test_a_shin_turned_as_far_as_its_bend_allows_keeps_its_bones_off_the_thigh_bone(built):
    together = limits.Together(built.skeleton)
    for bend in (-5, 0, 2, 5, 10, 20, 45, 90, 120, 140, 145, 150, 154, 158):
        touching_at_rest = -2 if bend <= 2 else -1
        for turn in together.room("shin_r", "rotation", {"shin_r": {"flexion": bend}}):
            least = min(least_gap(built, "femur", bone, bend, turn) for bone in ("tibia", "fibula"))
            assert least > touching_at_rest, f"{least:.1f} mm at {bend} degrees, turned by {turn:.0f}"


def test_the_tendon_below_the_kneecap_keeps_its_length_until_the_deepest_bends(built):
    V, tendon = part(built, "patella")[0], part(built, "patellar_ligament")
    foot = np.argsort(tendon[0][:, 1])[:5]

    def length(bend):
        M = pose.matrices(built.skeleton, {"shin": {"flexion": bend}})
        K = M[built.skeleton.index("kneecap_r")]
        tip = V[V[:, 1].argmin()] @ K[:3, :3].T + K[:3, 3]
        return np.linalg.norm(tip - pose.skin(*tendon[:3], M)[foot].mean(axis=0))

    for bend in range(0, 121, 15):
        assert 0.95 < length(bend) / length(0) < 1.12, bend
