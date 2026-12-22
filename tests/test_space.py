"""The pose space (ADR 22): the poses measured, the map, and the measures against the release's checks."""

import numpy as np
import pytest

from pipeline import kept, pose, space
from pipeline.checks import body
from pipeline.paths import BUILD

ROTS = [("a", "x", -10.0, 20.0), ("b", "y", -5.0, 5.0), ("c", "z", 0.0, 30.0)]


def test_each_rotation_alone_each_pair_and_every_corner_are_posed_once_then_random_poses_inside_the_box():
    angles, towards = space.poses(ROTS, 4, seed=1)
    fixed = angles[:-4]
    assert (
        len({tuple(row) for row in fixed}) == len(fixed) == 5 + 8 + 4
    )  # c has no end at 0; corners with c 0 are pairs
    assert [list(row) for row in fixed[:5]] == [[-10, 0, 0], [20, 0, 0], [0, -5, 0], [0, 5, 0], [0, 0, 30]]
    corners = {tuple(row) for row in fixed if all(a in (lo, hi) for a, (*_, lo, hi) in zip(row, ROTS))}
    assert len(corners) == 8 == space.cornered(ROTS, towards).sum()
    assert towards[:6].tolist() == [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, 1], [-1, -1, 0]]
    low, high = np.array([(lo, hi) for *_, lo, hi in ROTS]).T
    assert ((angles[-4:] >= low) & (angles[-4:] <= high)).all()
    assert space.spec(ROTS, [20, 0, 30]) == {"a": {"x": 20.0}, "c": {"z": 30.0}}
    assert space.label(ROTS, [20, 0, 30]) == "a.x 20 + c.z 30"


def test_an_end_the_rules_do_not_leave_is_posed_as_far_as_a_body_gets_and_random_poses_stay_inside():
    def allowed(angles):  # the others hold a back: a + 2 |b| up to 14
        return angles[:, 0] + 2 * np.abs(angles[:, 1]) <= 14

    angles, towards = space.poses(ROTS, 50, seed=3, allowed=allowed)
    assert len(angles) == len(towards) + 50 and allowed(angles).all()
    alone = {tuple(t): row for t, row in zip(towards.tolist(), angles)}
    assert alone[(1, 0, 0)].tolist() == [14, 0, 0] and alone[(-1, 0, 0)].tolist() == [-10, 0, 0]
    assert alone[(1, 1, 0)] == pytest.approx([20 * 14 / 30, 5 * 14 / 30, 0], abs=0.1)  # on the straight way there
    assert space.cornered(ROTS, towards).sum() == 8  # each corner of the box still has its pose


def test_a_chain_takes_the_sum_over_its_joints_and_shares_it_out():
    from pipeline import limits

    if not (BUILD / "model.pkl").exists():
        pytest.skip("build the model first")
    sk = space.load()[0].skeleton
    rots = {(target, rotation): ends for target, rotation, *ends in space.rotations(sk, "trunk", "limit")}
    ranges = limits.load(sk)
    assert rots[("spine", "rotation")][1] == sum(ranges[j]["rotation"]["limit"][1] for j in sk.chains["spine"])
    shares = space.spec([("spine", "rotation", *rots[("spine", "rotation")])], [rots[("spine", "rotation")][1] / 2], sk)
    assert shares["spine"]["rotation"] == [ranges[j]["rotation"]["limit"][1] / 2 for j in sk.chains["spine"]]


def _values(angles, rule):
    """Values that pass every limit, with those `rule(row)` names ({measure: value}) set."""
    values = np.array([[1.0 if m in space.LOW else 0.0 for m in space.MEASURES]] * len(angles))
    for p, row in enumerate(angles):
        for measure, value in rule(row).items():
            values[p, space.MEASURES.index(measure)] = value
    return values


def test_the_map_names_a_pair_where_neither_rotation_fails_alone_and_a_rotation_that_fails_alone_without_its_pairs():
    angles, towards = space.poses(ROTS, 40, seed=2)

    def rule(row):
        a, b, c = row
        return {"flipped round": 0.5 if (a, b) == (20, 5) else 0.0, "crossing": 0.1 if c >= 15 else 0.0}

    summary, rows = space.charted(
        ROTS, angles, towards, _values(angles, rule), np.full((len(angles), len(space.MEASURES)), ""), 40
    )
    named = {(r["measure"], r["combination"]): r for r in rows}
    assert set(named) == {("flipped round", "a.x 20 + b.y 5"), ("crossing", "c.z 30")}
    assert named[("flipped round", "a.x 20 + b.y 5")]["corners"] == 1.0  # both corners with a 20 and b 5 fail
    assert named[("flipped round", "a.x 20 + b.y 5")]["space"] == 0.0  # no random pose lands on the pair's corner
    turned = (angles[-40:, 2] >= 15).mean()
    assert named[("crossing", "c.z 30")]["space"] == pytest.approx(turned) and turned > 0
    by = {s["measure"]: s for s in summary}
    assert by["flipped round"]["corners"] == 2 / 8 and by["flipped round"]["beyond"] == 0.0
    assert by["crossing"]["corners"] == 4 / 8 and by["crossing"]["space"] == pytest.approx(turned)
    assert by["stretch low"]["corners"] == 0.0  # lower bounds pass at 1
    assert rows[0]["measure"] == "crossing"  # the broader failure first


pickled = pytest.mark.skipif(not (BUILD / "model.pkl").exists(), reason="build the model first")


@pickled
def test_the_shoulders_deep_muscles_keep_their_volume_with_the_arm_raised_and_turned():
    rigged, _ = space.load()
    sk = rigged.skeleton
    cell = {i.id: i.cell for i in rigged.instances}
    faces = body.Faces(rigged)
    raised = ({"flexion": 150, "rotation": 60}, {"flexion": 150, "abduction": 150}, {"flexion": 150, "horizontal": 60})
    for arm in raised:
        *_, volume = faces.of(pose.Motion(sk, []).solve({"upper_arm_l": arm}))
        for structure in ("teres_minor_l", "teres_major_l"):  # teres minor kept 0.17 at the first (ADR 29)
            assert volume[cell[structure]] > 0.8, (arm, structure)


@pickled
def test_the_calf_keeps_its_volume_and_its_place_with_the_knee_fully_bent_and_the_skin_behind_it_folds_less():
    rigged, light = space.load()
    sk = rigged.skeleton
    cell = {i.id: i.cell for i in rigged.instances}
    faces = body.Faces(rigged)
    for bent in ({"shin": {"flexion": 160}}, {"thigh": {"flexion": 125}, "shin": {"flexion": 145}}):
        q = pose.Motion(sk, []).solve(bent)
        matrices = pose.skin_matrices(sk, pose.world_matrices(sk, q))
        *_, volume = faces.of(q)
        for structure in ("popliteus_l", "soleus_l", "gastrocnemius_medial_l", "gastrocnemius_lateral_l"):
            assert volume[cell[structure]] > 0.6, (bent, structure)  # popliteus kept 0.30 at the first (ADR 31)
        muscles = rigged.layers["muscles"]
        calf = np.isin(muscles.cell, [cell["popliteus_l"], cell["soleus_l"]])
        posed = pose.skin(muscles.V[calf].astype(np.float64), muscles.joints[calf], muscles.weights[calf], matrices)
        shin = sk.index("shin_l")
        rigid = muscles.V[calf] @ matrices[shin, :3, :3].T + matrices[shin, :3, 3]
        below = (muscles.V[calf] - sk.positions[shin]) @ [0, -1, 0] > 0.03  # below the joint line
        assert np.percentile(np.linalg.norm(posed - rigid, axis=1)[below], 90) < 0.005  # it stays on the shin
    faces = body.Faces(light)
    _, flipped, _ = faces.shares(faces.of(pose.Motion(sk, []).solve({"shin": {"flexion": 145}})))
    assert flipped < 0.005  # 0.74 % of the lighter model's triangles before (ADR 31)


@pickled
def test_the_command_measures_a_limb_on_both_models_writes_the_map_and_reuses_what_it_measured(tmp_path, monkeypatch):
    monkeypatch.setattr(space, "LIMBS", {"toes": ("toes_l",)})
    monkeypatch.setattr(space, "OUT", tmp_path)
    monkeypatch.setattr(kept, "build_of", lambda body: tmp_path)
    monkeypatch.setenv("PIPELINE_JOBS", "1")
    logs = []
    charts = space.run(["toes"], ["easy"], 2, log=logs.append)
    chart = charts[("toes", "easy")]
    assert chart["poses"] == 4 and chart["corners"] == 2  # the ends are the corners, then two random poses
    assert [s["measure"] for s in chart["summary"]] == space.MEASURES
    assert not chart["rows"]  # the toes alone fail nothing
    assert "## toes, easy" in (tmp_path / "map.md").read_text()
    monkeypatch.setitem(space.LIMIT, "stretch high", 1.0)  # any lengthening fails: judged again, not measured
    logs.clear()
    chart = space.run(["toes"], ["easy"], 2, log=logs.append)[("toes", "easy")]
    assert not any("measuring" in line for line in logs)
    assert {r["combination"] for r in chart["rows"] if r["measure"] == "stretch high"} >= {"toes.extension 60"}
