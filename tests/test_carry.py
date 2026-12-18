"""Motion carried to another body (DESIGN 43): the lengths of a file, the body it is written on, the poses fitted
together, and what comes out for the examples."""

import copy
import json
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

from pipeline import anchors, build, carry, pose, trace
from pipeline.paths import BODIES, RIG, ROOT, build_of, dist_of
from tests.shapes import chain_skeleton

HERS = build_of("female")
made = pytest.mark.skipif(
    not ((HERS / "motion.json").exists() and (HERS / "model.pkl").exists()), reason="build the female body first"
)

FILE = {
    "poses": {
        "hang": {"setup": "gym", "hold": {"palm": "bar"}},
        "lean": {
            "setup": "gym",
            "hold": {"palm_r": {"prop": "bar", "at": 0.2}, "palm_l": {"prop": "ring", "swing": [0.1, 0]}},
        },
        "float": {"lift": 0.5, "thigh": {"flexion": 30}},
        "float_again": {"lift": 0.1, "thigh": {"flexion": 30}},
        "alone": {"thigh": {"flexion": 31}},
    },
    "clips": {
        "jump": {"keys": [[0.0, "hang"], [1.0, "float", {"hop": 0.1}]]},
        "swing": {"keys": [[0.0, "lean", {"hold": {"palm_r": {"prop": "bar", "at": 0.4}}}], [1.0, "lean"]]},
    },
    "setups": {
        "gym": {
            "props": [
                {"id": "bar", "kind": "cylinder", "axis": "x", "radius": 0.014, "length": 1.2, "at": [0.0, 2.0, 0.0]},
                {"id": "roller", "kind": "cylinder", "axis": "x", "radius": 0.08, "length": 0.4, "at": [0, 0.08, 0]},
                {"id": "box", "kind": "box", "size": [0.4, 0.5, 0.6], "at": [0.0, 0.25, 0.0]},
                {"id": "ring", "kind": "ring", "at": [0.2, 3.0, 0.0], "strap": 0.5, "radius": 0.1, "tube": 0.014},
            ]
        }
    },
    "anchors": {},
}  # fmt: skip


def test_lengths_take_the_bodys_size_and_what_a_hand_closes_on_keeps_its_thickness():
    before = copy.deepcopy(FILE)
    half = carry.sized(FILE, 0.5)
    assert FILE == before  # the file itself is left alone
    bar, roller, box, ring = half["setups"]["gym"]["props"]
    assert bar == {**before["setups"]["gym"]["props"][0], "length": 0.6, "at": [0.0, 1.0, 0.0]}
    assert roller["radius"] == 0.04 and roller["length"] == 0.2
    assert box["size"] == [0.2, 0.25, 0.3] and box["at"] == [0.0, 0.125, 0.0]
    assert (ring["strap"], ring["at"], ring["radius"], ring["tube"]) == (0.25, [0.1, 1.5, 0.0], 0.1, 0.014)
    assert half["poses"]["lean"]["hold"]["palm_r"] == {"prop": "bar", "at": 0.1}
    assert half["poses"]["lean"]["hold"]["palm_l"] == {"prop": "ring", "swing": [0.05, 0.0]}
    assert half["poses"]["float"] == {"lift": 0.25, "thigh": {"flexion": 30}}
    assert half["clips"]["jump"]["keys"] == [[0.0, "hang"], [1.0, "float", {"hop": 0.05}]]
    assert half["clips"]["swing"]["keys"][0][2] == {"hold": {"palm_r": {"prop": "bar", "at": 0.2}}}


def test_a_motion_file_is_refused_on_a_body_it_is_not_written_on(tmp_path):
    sk = chain_skeleton()
    (tmp_path / "hers.json").write_text(json.dumps({"body": "female", "poses": {"a": {"lift": 0.1}}}))
    assert pose.load(tmp_path / "hers.json", strict=True)["body"] == "female"
    with pytest.raises(ValueError, match="motion file of the female body on the male one"):
        pose.Motion(sk, tmp_path / "hers.json")
    sk.body = "female"
    assert list(pose.Motion(sk, tmp_path / "hers.json").poses) == ["a"]
    (tmp_path / "his.json").write_text(json.dumps({"poses": {"b": {"lift": 0.1}}}))
    with pytest.raises(ValueError, match="motion file of the male body on the female one"):
        pose.Motion(sk, tmp_path / "his.json")
    with pytest.raises(ValueError, match="others of its folder are not"):
        pose.load(tmp_path)
    with pytest.raises(ValueError, match="'other' is not one of"):
        (tmp_path / "other.json").write_text(json.dumps({"body": "other", "poses": {}}))
        pose.load(tmp_path / "other.json", strict=True)


def test_poses_that_a_clip_joins_or_that_have_the_same_angles_are_fitted_together():
    assert sorted(map(sorted, carry._alike(FILE["poses"]))) == [["alone"], ["float", "float_again"], ["hang", "lean"]]
    groups = {tuple(sorted(poses)): clips for poses, clips in carry._groups(FILE)}
    assert groups == {("float", "float_again", "hang", "lean"): ["jump", "swing"], ("alone",): []}


def test_a_passed_key_is_reached_where_the_shared_clock_shows_its_time():
    keys = [[0.0, "a"], [1.0, "b", {"pass": True}], [2.0, "c"], [3.0, "d", {"pass": True}], [5.0, "e"]]
    assert (
        carry._reached(keys, 0, 151) == 0 and carry._reached(keys, 2, 151) == 60 and carry._reached(keys, 4, 151) == 150
    )
    assert carry._reached(keys, 1, 151) == 30  # halfway between its stops the ease is halfway as well
    f = carry._reached(keys, 3, 151)  # a third of the way from 2 to 5 s
    s = (f / pose.FPS - 2.0) / 3.0
    assert s * s * (3 - 2 * s) == pytest.approx(1 / 3, abs=0.01) and f > 90


# ---- the examples on her


@made
def test_her_examples_are_his_by_name_with_angles_near_his():
    his, hers = pose.load(RIG / "motion"), pose.load(HERS / "motion.json")
    assert hers["body"] == "female"
    for section in ("poses", "clips", "setups"):
        assert set(hers[section]) == set(his[section]), section
    m = pickle.loads((build_of(BODIES[0]) / "model.pkl").read_bytes())
    sk = m.skeleton
    motion = pose.Motion(sk, RIG / "motion", body=pose.Body(m), anchors=anchors.load(sk))
    most = {}
    for name, spec in hers["poses"].items():
        q = motion.solve({j: r for j, r in spec.items() if j != "root"})
        alike = np.abs((q * motion.local(name)[0]).sum(1))[1:]  # all but the root, which the holds turn
        most[name] = float(np.degrees(2 * np.arccos(np.clip(alike.min(), 0, 1))))
        assert {"reach", *spec} >= {k for k in motion.poses[name] if k in pose.NOT_ANGLES and k != "hang"}
    assert max(most.values()) < 10, {k: round(v, 1) for k, v in most.items() if v > 8}
    assert most["rest"] == 0.0 and not set(hers["poses"]["rest"]) - {"public"}  # the rest pose stays the rest pose


@made
def test_what_holds_her_turns_her_as_it_turns_him_and_hardly_where_that_is_much():
    turns = []
    for body in BODIES:
        m = pickle.loads((build_of(body) / "model.pkl").read_bytes())
        motion = pose.Motion(m.skeleton, body=pose.Body(m), anchors=anchors.load(m.skeleton))
        held = [name for name in motion.poses if anchors.pose_hold(motion, name)[1]]
        placed = {name: anchors.place_pose(m, motion, name)[0][0] for name in held}
        turns.append({name: pose.qmul(q, pose.qconj(motion.local(name)[0][0])) for name, q in placed.items()})

    def degrees(q):
        return float(np.degrees(2 * np.arccos(min(1.0, abs(q[3])))))

    his, hers = turns
    much = {name for name, turn in his.items() if degrees(turn) > carry.TURNED}
    assert much and len(his) > 2 * len(much)
    for name, turn in hers.items():
        apart = degrees(turn) if name in much else degrees(pose.qmul(turn, pose.qconj(his[name])))
        assert apart < 1.5, (name, degrees(his[name]), degrees(turn))


def test_a_joint_that_jumps_to_another_place_in_one_frame_is_found():
    sk = chain_skeleton()
    frames = 40
    clip = {
        "rotations": np.tile(pose.IDENTITY, (frames, len(sk.names), 1)),
        "root_translation": np.outer(np.arange(frames), (0.01, 0.0, 0.0)),  # 10 mm a frame
    }
    assert carry._jump(sk, clip)[0] < 1e-9
    clip["root_translation"] = np.outer(np.maximum(np.arange(frames) - 20, 0), (0.01, 0.0, 0.0))  # standing, then off
    assert carry._jump(sk, clip)[0] < 1e-9
    clip["root_translation"][30:] += (0.0, 0.0, 0.05)  # 50 mm aside in one frame
    far, frame, _ = carry._jump(sk, clip)
    assert far == pytest.approx(np.hypot(0.01, 0.05) - 0.03) and frame == 30


@made
def test_no_joint_of_hers_jumps_in_a_frame():
    m = pickle.loads((HERS / "model.pkl").read_bytes())
    motion = pose.Motion(m.skeleton, body=pose.Body(m), anchors=anchors.load(m.skeleton))
    for clip in build.sample_clips(m, motion):
        assert carry._jump(m.skeleton, clip)[0] < 0.005, clip["name"]


@made
def test_a_file_of_his_is_carried_to_her_by_the_command(tmp_path):
    his = {
        "anchors": {
            "knuckle": {"joint": "forearm", "at": [-0.03, -0.3, 0.0], "facing": [0, -1, 0], "region": ["forearm"]},
        },
        "setups": {"low_bar": {"props": [
            {"id": "bar", "kind": "cylinder", "axis": "x", "radius": 0.014, "length": 1.2, "at": [0.0, 2.0, 0.0]},
        ]}},
        "poses": {
            "hang_wide": {"base": "chin_up_hang", "upper_arm": {"abduction": -3}},  # on an example, in its setup
            "on_knuckles": {"base": "plank", "hold": {"knuckle": "floor", "ball": "floor"}},  # on a place of its own
            "under_the_bar": {"setup": "low_bar"},
        },
        # one of its keys is the examples'
        "clips": {
            "up": {"setup": "pullup_bar", "keys": [[0.0, "hang_wide"], [1.0, "chin_up_top"], [2.0, "hang_wide"]]},
        },
    }  # fmt: skip
    (tmp_path / "his.json").write_text(json.dumps(pose.public_form(his)))  # a JSON file is in the public form
    env = {**os.environ, "PIPELINE_JOBS": "2"}
    command = [sys.executable, "-m", "pipeline", "carry", str(tmp_path / "his.json"), "--body", "female"]
    done = subprocess.run(
        [*command, "--out", str(tmp_path / "hers.json")], cwd=ROOT, env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, (done.stdout + done.stderr)[-3000:]
    assert "on the female body" in done.stdout
    hers = pose.load(tmp_path / "hers.json", strict=True)  # in the public form, as an app reads it
    assert hers["body"] == "female" and set(hers["poses"]) == set(his["poses"]) and set(hers["clips"]) == {"up"}
    bar = hers["setups"]["low_bar"]["props"][0]
    size = bar["at"][1] / 2.0
    assert 0.9 < size < 0.95 and bar["radius"] == 0.014 and bar["length"] == pytest.approx(1.2 * size, abs=1e-6)
    assert hers["anchors"]["knuckle"]["joint"] == "forearm"
    assert hers["poses"]["on_knuckles"]["hold"] == {"knuckle": {"prop": "floor"}, "ball": {"prop": "floor"}}


@made
def test_a_pose_the_same_on_both_sides_stays_so():
    poses = pose.load(HERS / "motion.json")["poses"]
    for name in ("squat_bottom", "push_up_bottom", "chin_up_top", "handstand_push_up_bottom"):
        for joint, angles in poses[name].items():
            if joint.endswith("_r"):
                assert angles == pytest.approx(poses[name][f"{joint[:-2]}_l"], abs=1e-6), (name, joint)
        assert poses[name].get("root", {}).get("rotation", 0.0) == 0.0, name


@made
def test_the_file_she_ships_reads_back_as_it_is():
    folder = dist_of("female")
    if not folder.exists():
        pytest.skip("build the female body first")
    meta = json.loads((folder / "human-muscle-rig.female.json").read_text())
    m = pickle.loads((HERS / "model.pkl").read_bytes())
    motion = pose.Motion(m.skeleton, folder / meta["files"]["motion"], anchors=anchors.load(m.skeleton))
    for name, setup in motion.setups.items():  # no length of it changes by reading it
        assert [prop.describe() for prop in setup.values()] == meta["setups"][name]["props"], name
    for name in ("plank", "chin_up_hang", "glute_bridge"):
        q, root = anchors.place_pose(m, motion, name)
        assert root == pytest.approx(meta["poses"][name]["rootTranslation"], abs=1e-4), name
        for joint, rotation in meta["poses"][name]["rotations"].items():
            assert abs(q[m.skeleton.index(joint)] @ rotation) > 1 - 1e-6, (name, joint)


def test_carry_base_key_tracks_balance_yaml(monkeypatch, tmp_path):
    rig = tmp_path / "rig"
    rig.mkdir()
    for name in ("anchors.yaml", "limits.yaml", "balance.yaml"):
        (rig / name).write_text("v: 1\n", encoding="utf-8")
    monkeypatch.setattr(carry, "RIG", rig)
    monkeypatch.setattr(carry, "build_of", lambda b: tmp_path / f"b_{b}")
    k1 = carry._carry_base_key(1.65, False)
    (rig / "balance.yaml").write_text("v: 2\n", encoding="utf-8")
    k2 = carry._carry_base_key(1.65, False)
    assert k1 != k2


def test_the_carried_groups_are_kept_while_the_code_that_worked_them_out_is(tmp_path):
    store = tmp_path / "carry-groups"
    store.mkdir()
    with trace.recording() as work:
        carry._alike({})
    made = trace.code_of(work)
    (store / "code.json").write_text(json.dumps(made), encoding="utf-8")
    (store / "group.json").write_text("{}", encoding="utf-8")
    assert carry._kept(store) == made

    made["code"]["pipeline/carry.py"]["_alike"] = "0" * 16  # the code changed since
    (store / "code.json").write_text(json.dumps(made), encoding="utf-8")
    assert carry._kept(store) is None and not store.exists()


def test_the_carried_groups_are_made_anew_when_the_bodys_own_numbers_change(monkeypatch, tmp_path):
    """Her segment masses (`balance` in rig/bodies/female.yaml) weigh in the fit, and her models do not hold them."""
    rig = tmp_path / "rig"
    (rig / "bodies").mkdir(parents=True)
    monkeypatch.setattr(carry, "RIG", rig)
    monkeypatch.setattr(carry, "BODY", "female")
    monkeypatch.setattr(carry, "build_of", lambda b: tmp_path / f"b_{b}")
    own = rig / "bodies" / "female.yaml"
    own.write_text("balance: {segments: {thigh: [0.146, 0.36]}}\n", encoding="utf-8")
    before = carry._carry_base_key(0.925, False)
    own.write_text("balance: {segments: {thigh: [0.150, 0.36]}}\n", encoding="utf-8")
    assert carry._carry_base_key(0.925, False) != before
