import copy
import functools
import json
import pickle
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import anchors, balance, carry, kept, limits, motionfile, placing, pose, refit
from pipeline.checks import holds
from pipeline.paths import BODIES, RIG, ROOT, build_of, dist_of
from tests.shapes import chain_skeleton

HERS = build_of("female")
made = pytest.mark.skipif(
    not ((HERS / "motion.json").exists() and (HERS / "model.pkl").exists()), reason="build the female body first"
)


@functools.cache
def built(body):
    m, light = (pickle.loads((build_of(body) / f"{name}.pkl").read_bytes()) for name in ("model", "lite"))
    return refit.Figure(m, light, None), pose.Body(m), anchors.load(m.skeleton)


@pytest.fixture
def to_her(monkeypatch, tmp_path):
    monkeypatch.setattr(carry, "_figure", built)
    monkeypatch.setattr(carry, "BODY", "female")
    monkeypatch.setattr(kept, "where", lambda name, body=None: tmp_path / "kept" / f"{name}.json")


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
        "jump": {"keys": [[0.0, "hang", {}], [1.0, "float", {"hop": 0.1}]]},
        "swing": {"keys": [[0.0, "lean", {"hold": {"palm_r": {"prop": "bar", "at": 0.4}}}], [1.0, "lean", {}]]},
    },
    "setups": {
        "gym": {
            "props": [
                {"id": "bar", "kind": "cylinder", "axis": "x", "radius": 0.014, "length": 1.2, "at": [0.0, 2.0, 0.0],
                 "finish": "steel", "edge": 0.01, "bend": 0.1},
                {"id": "roller", "kind": "cylinder", "axis": "x", "radius": 0.08, "length": 0.4, "at": [0, 0.08, 0],
                 "edge": 0.02},
                {"id": "box", "kind": "box", "size": [0.4, 0.5, 0.6], "at": [0.0, 0.25, 0.0], "edge": 0.01},
                {"id": "ring", "kind": "ring", "at": [0.2, 3.0, 0.0], "strap": 0.5, "radius": 0.1, "tube": 0.014},
            ]
        }
    },
    "anchors": {},
}  # fmt: skip


def test_lengths_take_the_bodys_size_and_what_a_hand_closes_on_keeps_its_thickness():
    before = copy.deepcopy(FILE)
    half = carry.sized(FILE, 0.5)
    assert FILE == before
    bar, roller, box, ring = half["setups"]["gym"]["props"]
    assert bar == {**before["setups"]["gym"]["props"][0], "length": 0.6, "at": [0.0, 1.0, 0.0], "bend": 0.05}
    assert roller["radius"] == 0.04 and roller["length"] == 0.2 and roller["edge"] == 0.01
    assert box["size"] == [0.2, 0.25, 0.3] and box["at"] == [0.0, 0.125, 0.0] and box["edge"] == 0.005
    assert (ring["strap"], ring["at"], ring["radius"], ring["tube"]) == (0.25, [0.1, 1.5, 0.0], 0.1, 0.014)
    assert half["poses"]["lean"]["hold"]["palm_r"] == {"prop": "bar", "at": 0.1}
    assert half["poses"]["lean"]["hold"]["palm_l"] == {"prop": "ring", "swing": [0.05, 0.0]}
    assert half["poses"]["float"] == {"lift": 0.25, "thigh": {"flexion": 30}}
    assert half["clips"]["jump"]["keys"] == [[0.0, "hang", {}], [1.0, "float", {"hop": 0.05}]]
    assert half["clips"]["swing"]["keys"][0][2] == {"hold": {"palm_r": {"prop": "bar", "at": 0.2}}}


def test_a_motion_file_is_refused_on_a_body_it_is_not_written_on(tmp_path):
    sk = chain_skeleton()
    (tmp_path / "hers.json").write_text(json.dumps({"body": "female", "poses": {"a": {"lift": 0.1}}}))
    assert motionfile.load(tmp_path / "hers.json", strict=True)["body"] == "female"
    with pytest.raises(ValueError, match="motion file of the female body on the male one"):
        pose.Motion(sk, tmp_path / "hers.json")
    sk.body = "female"
    assert list(pose.Motion(sk, tmp_path / "hers.json").poses) == ["a"]
    (tmp_path / "his.json").write_text(json.dumps({"poses": {"b": {"lift": 0.1}}}))
    with pytest.raises(ValueError, match="motion file of the male body on the female one"):
        pose.Motion(sk, tmp_path / "his.json")
    with pytest.raises(ValueError, match="others of its folder are not"):
        motionfile.load(tmp_path)
    with pytest.raises(ValueError, match="'other' is not one of"):
        (tmp_path / "other.json").write_text(json.dumps({"body": "other", "poses": {}}))
        motionfile.load(tmp_path / "other.json", strict=True)


def test_poses_that_a_clip_joins_or_that_have_the_same_angles_are_fitted_together():
    assert sorted(map(sorted, carry._alike(FILE["poses"]))) == [["alone"], ["float", "float_again"], ["hang", "lean"]]
    groups = {tuple(sorted(poses)): clips for poses, clips in carry._groups(FILE)}
    assert groups == {("float", "float_again", "hang", "lean"): ["jump", "swing"], ("alone",): []}


def test_a_passed_key_is_reached_where_the_shared_clock_shows_its_time():
    passed = {"pass": True}
    keys = [[0.0, "a", {}], [1.0, "b", passed], [2.0, "c", {}], [3.0, "d", passed], [5.0, "e", {}]]
    *others, f, last = refit.reached(keys, 151)
    assert others == [0, 30, 60] and last == 150 and refit.reached(keys, 141)[-1] == 140
    s = (f / pose.FPS - 2.0) / 3.0
    assert s * s * (3 - 2 * s) == pytest.approx(1 / 3, abs=0.01) and f > 90


def test_the_later_of_two_holds_says_how_a_hand_keeps_its_direction(monkeypatch):
    def target(kind, tilt=None):
        return SimpleNamespace(kind=kind, tilt=tilt, direction=kind)

    monkeypatch.setattr(anchors, "_is_arm", lambda _, joint: joint == 1)
    sk, hand, fingers = SimpleNamespace(below=lambda _: [1, 2, 3]), SimpleNamespace(joint=2), SimpleNamespace(joint=3)
    assert refit.grips(sk, [1], [(hand, target("plane")), (hand, target("line"))]) == {2: "line"}
    assert refit.grips(sk, [1], [(hand, target("line")), (hand, target("point"))]) == {2: None}
    assert refit.grips(sk, [1], [(hand, target("plane", tilt=30.0))]) == {}
    assert refit.grips(sk, [1], [(hand, target("line")), (fingers, target("line"))]) == {}
    assert refit.grips(sk, [0], [(hand, target("line"))]) == {}


def test_the_poses_around_a_place_give_way_where_a_clip_goes_farther_past_a_rule_than_he_does():
    within, between = np.full((3 * pose.FPS + 1, 2), -np.inf), int(1.5 * pose.FPS)
    his, hers = within.copy(), within.copy()
    hers[between] = 0.65, 0.004
    keys = [[0.0, "a", {}], [1.0, "b", {}], [2.0, "c", {}], [3.0, "d", {}]]
    her = SimpleNamespace(
        rules=SimpleNamespace(excess_of=np.copy),
        motion=SimpleNamespace(clips={"clip": {"keys": keys}}),
        between=np.array([0.25, 0.005]),
    )

    def pressed(past):
        return carry._pressed(her, "clip", {"rotations": past}, lambda: his)

    assert pressed(within) == {}
    assert set(pressed(hers)) == {"b", "c"}
    assert all(far[0] == pytest.approx(0.4) and far[1] < 0 for far in pressed(hers).values())
    his[10, 0] = 0.6
    assert pressed(hers)["b"][0] == pytest.approx(0.05)
    his[10, 0] = 0.7
    assert pressed(hers) == {}


def test_the_poses_around_a_place_shift_the_weight_where_a_clip_nearly_tips_and_his_does_not():
    keys = [[0.0, "a", {}], [1.0, "b", {}], [1.2, "c", {}], [2.2, "d", {}]]
    inside, way = np.full(67, 0.02), np.tile([0.6, -0.8], (67, 1))
    clip = {"rotations": np.tile(pose.IDENTITY, (67, 1, 1)), "root_translation": np.zeros((67, 3)), "loop": False}
    her = SimpleNamespace(
        sk=chain_skeleton(),
        motion=SimpleNamespace(clips={"clip": {"keys": keys}}),
        mass=SimpleNamespace(centre=lambda world: np.array([0.0, 0.981, 0.0])),
        borne=lambda clip: (inside, way),
    )

    def tipping(his):
        return carry._tipping(her, "clip", clip, lambda: np.array([0.03, his]))

    assert tipping(his=0.02) == {}
    inside[33] = 0.004
    assert tipping(his=0.003) == {}
    found = tipping(his=0.02)
    assert set(found) == {("clip", 30), ("clip", 36)}
    path = np.interp(np.arange(67), [0, 30, 36, 66], [0.0, 1.0, 1.0, 0.0])[:, None] * np.linalg.norm(found["clip", 30])
    gained = (path - 0.1 * balance._rate(path, loop=False))[33, 0]
    assert found["clip", 36] == pytest.approx(found["clip", 30]) and found["clip", 30] @ way[33] > 0
    assert gained == pytest.approx(0.010)


@pytest.mark.parametrize("frames", [(0, 30, 60), (0, 12, 15, 21), (0, 2, 4, 8)])
@pytest.mark.parametrize("loop", [True, False])
def test_the_weight_is_shifted_towards_the_support_also_where_a_loop_closes(loop, frames):
    count, way = frames[-1] + 1, np.array([0.6, -0.8])
    keys = [[f / pose.FPS, str(f), {}] for f in frames]
    clip = {"rotations": np.tile(pose.IDENTITY, (count, 1, 1)), "root_translation": np.zeros((count, 3)), "loop": loop}
    for worst in range(count):
        inside = np.where(np.arange(count) == worst, 0.004, 0.02)
        her = SimpleNamespace(
            sk=chain_skeleton(),
            motion=SimpleNamespace(clips={"clip": {"keys": keys}}),
            mass=SimpleNamespace(centre=lambda world: np.array([0.0, 2.0, 0.0])),
            borne=lambda clip, inside=inside: (inside, np.tile(way, (count, 1))),
        )
        for shift in carry._tipping(her, "clip", clip, lambda: np.full(count, 0.02)).values():
            assert 0 < shift @ way <= 0.010 + 1e-12, worst


@made
def test_one_or_several_threads_carry_a_file_to_the_same_angles(monkeypatch, to_her):
    his = motionfile.load(motionfile.examples(BODIES[0]))
    clips = {name: his["clips"][name] for name in ("side_bend", "chin_up")}
    names = {key[1] for spec in clips.values() for key in spec["keys"]}
    data = {**his, "clips": clips, "poses": {name: motionfile.based(his["poses"], name) for name in names}}
    flat, found = carry._written(data, before=False), []
    for jobs in ("1", "3"):
        monkeypatch.setenv("PIPELINE_JOBS", jobs)
        found.append(carry._work(data, flat, False, carry._pieces(data, flat)))
    assert json.dumps(found[0]) == json.dumps(found[1])
    assert not any(group["fails"] or group["as_written"] or group["clips"] for group in found[0])


@made
def test_a_pose_carried_to_the_body_it_is_written_on_stays_as_it_is():
    m, light = (pickle.loads((build_of(BODIES[0]) / f"{name}.pkl").read_bytes()) for name in ("model", "lite"))
    him, changed = refit.Figure(m, light, pose.Motion.of(m)), {}
    for name in him.motion.poses:
        seen = refit.touches(him, [name], [], keyed=set())
        fit, again = (refit.Fit(him, seen, [name], 1.0, him.sk.offsets[0]) for _ in range(2))
        angles, (most, *_) = fit.solve()
        assert again.solve()[0] == angles and again.x.tobytes() == fit.x.tobytes(), name
        changed[name] = abs(most)
        kept = {j: own for j, own in fit.base.items() if j != "root" and not any(j == k for k, _ in fit.made_up)}
        for joint, own in kept.items():
            for rotation, degrees in angles[joint].items():
                assert degrees == pytest.approx(own.get(rotation, 0.0), abs=abs(most) + 1e-3), (name, joint)
    assert max(changed.values()) < 1 and np.mean([most < 0.01 for most in changed.values()]) > 0.9, changed


@made
def test_her_examples_are_his_by_name_with_angles_near_his():
    his, hers = motionfile.load(RIG / "motion"), motionfile.load(HERS / "motion.json")
    assert hers["poses"]["rest"] == his["poses"]["rest"]
    assert hers["body"] == "female"
    for section in ("poses", "clips", "setups"):
        assert set(hers[section]) == set(his[section]), section
    m = pickle.loads((build_of(BODIES[0]) / "model.pkl").read_bytes())
    motion = pose.Motion.of(m)
    most = {}
    for name, spec in hers["poses"].items():
        q = motion.solve({j: r for j, r in spec.items() if j != "root"})
        alike = np.abs((q * motion.local(name)[0]).sum(1))[1:]
        most[name] = float(np.degrees(2 * np.arccos(np.clip(alike.min(), 0, 1))))
        assert {"reach", *spec} >= {k for k in motion.poses[name] if k in motionfile.NOT_ANGLES and k != "hang"}
    assert max(most.values()) < 10, {k: round(v, 1) for k, v in most.items() if v > 8}
    assert most["rest"] == 0.0 and not set(hers["poses"]["rest"]) - {"public"}


@made
def test_what_holds_her_turns_her_as_it_turns_him_and_hardly_where_that_is_much():
    turns = []
    for body in BODIES:
        m = pickle.loads((build_of(body) / "model.pkl").read_bytes())
        motion = pose.Motion.of(m)
        held = [name for name in motion.poses if anchors.pose_hold(motion, name)[1]]
        placed = {name: placing.place_pose(m, motion, name)[0][0] for name in held}
        turns.append({name: pose.qmul(q, pose.qconj(motion.local(name)[0][0])) for name, q in placed.items()})

    def degrees(q):
        return float(np.degrees(2 * np.arccos(min(1.0, abs(q[3])))))

    his, hers = turns
    much = {name for name, turn in his.items() if degrees(turn) > refit.TURNED}
    assert much and len(his) > 2 * len(much)
    for name, turn in hers.items():
        apart = degrees(turn) if name in much else degrees(pose.qmul(turn, pose.qconj(his[name])))
        assert apart < 1.5, (name, degrees(his[name]), degrees(turn))


def test_the_floor_and_feet_are_checked_between_the_keys_on_both_models(monkeypatch):
    from types import SimpleNamespace

    sk = chain_skeleton()
    her = SimpleNamespace(m=SimpleNamespace(skeleton=sk), light=None)
    motion = SimpleNamespace(anchors={}, setups={}, clips={"lift": {"keys": [[0, "a"], [1, "b"]]}})
    motion.only = lambda *_: motion
    frames = pose.FPS + 1
    clip = {
        "name": "lift",
        "times": np.arange(frames) / pose.FPS,
        "rotations": np.tile(pose.IDENTITY, (frames, len(sk.names), 1)),
        "root_translation": np.zeros((frames, 3)),
        "holds": [],
        "setup": None,
        "loop": False,
    }
    her.motion, her.sk = motion, sk
    checks = {"anchors and props", "anchors and props, lite", "stance", "stance, lite"}

    def judge(source, _):
        return 7 / pose.FPS not in source.clips[0]["times"], "frame 7"

    for name in set(carry.EVERY_FRAME + carry.SOME_FRAMES) | checks:
        monkeypatch.setitem(carry.check_run.CHECKS, name, judge if name in checks else lambda *_: (True, ""))
    assert set(carry._problems(her, [], [clip])) == {f"{name}: frame 7" for name in checks}


def test_a_single_floor_support_keeps_the_angles_only_if_the_whole_group_passes(monkeypatch):
    from types import SimpleNamespace

    sk = chain_skeleton()
    named = {
        "back": anchors.Anchor("back", region=(0,)),
        "heel": anchors.Anchor("heel", joint=1),
        "body": anchors.Anchor("body", region=tuple(range(len(sk.names)))),
    }
    poses = {
        "first": {"hold": {"back": "floor"}},
        "last": {"hold": {"back": "floor"}},
        "foot": {"hold": {"heel": "floor"}},
        "both": {"hold": {"back": "floor", "heel": "floor"}},
        "whole": {"hold": {"body": "floor"}},
    }
    clips = {"roll": {"keys": [[0, "first", {}], [1, "last", {}]]}}
    motion = SimpleNamespace(skeleton=sk, anchors=named, poses=poses, clips=clips, setups={})
    todo = [(["first", "last"], ["roll"], None), *[([n], [], None) for n in ("foot", "both", "whole")]]
    checked = {("pose", "first"): [], ("pose", "last"): [], ("clip", "roll"): []}

    def judge(her, names, played):
        assert set([("pose", n) for n in names] + [("clip", c) for c in played]) == set(checked)
        return {key: why for key, why in checked.items() if why}

    monkeypatch.setattr(carry, "_fails", judge)
    her = SimpleNamespace(motion=motion, played=clips.get)
    kept, *others = carry._resting(her, todo)
    assert not any(others) and kept.her is her and not kept.changes and not kept.fails
    for unit in checked:
        checked[unit] = ["contact"]
        assert not any(carry._resting(her, todo))
        checked[unit] = []
    clips["roll"]["keys"][1][2]["hold"] = {"back": "floor", "heel": "floor"}
    checked.clear()
    assert not any(carry._resting(her, todo))


def test_a_joint_that_jumps_to_another_place_in_one_frame_is_found():
    sk = chain_skeleton()
    frames = 40
    clip = {
        "rotations": np.tile(pose.IDENTITY, (frames, len(sk.names), 1)),
        "root_translation": np.outer(np.arange(frames), (0.01, 0.0, 0.0)),
    }
    assert carry._jump(sk, clip)[0] < 1e-9
    clip["root_translation"] = np.outer(np.maximum(np.arange(frames) - 20, 0), (0.01, 0.0, 0.0))
    assert carry._jump(sk, clip)[0] < 1e-9
    clip["root_translation"][30:] += (0.0, 0.0, 0.05)
    far, frame, _ = carry._jump(sk, clip)
    assert far == pytest.approx(np.hypot(0.01, 0.05) - 0.03) and frame == 30


@made
def test_a_whole_body_support_also_keeps_the_lighter_surface_on_the_floor(to_her):
    data = motionfile.load(motionfile.examples(BODIES[0]))
    flat = carry._written(data, False)
    name = "supine_rest"
    group = next(group for group in carry._pieces(data, flat) if name in group[0])
    (result,) = carry._work(data, flat, False, [group])
    assert not result["fails"]
    her = carry._playing("female", flat, False)
    motion = her.motion.replaced(result["poses"])
    rotations, root = placing.place_pose(her.m, motion, name)
    bones = pose.skin_matrices(her.sk, pose.world_matrices(her.sk, rotations, root))
    for surface in (her.skin, her.stands):
        assert abs(surface.posed(bones)[:, 1].min()) <= holds.HOLD_LIMITS["miss"]


@made
def test_no_joint_of_hers_jumps_in_a_frame():
    hers = pickle.loads((HERS / "release.pkl").read_bytes())
    for clip in hers.clips:
        assert carry._jump(hers.rigged.skeleton, clip)[0] < 0.005, clip["name"]


@made
def test_a_file_of_his_is_carried_to_her(tmp_path, to_her):
    his = {
        "anchors": {
            "knuckle": {"joint": "forearm", "at": [-0.03, -0.3, 0.0], "facing": [0, -1, 0], "region": ["forearm"]},
        },
        "setups": {"low_bar": {"props": [
            {"id": "bar", "kind": "cylinder", "axis": "x", "radius": 0.014, "length": 1.2, "at": [0.0, 2.0, 0.0]},
        ]}},
        "poses": {
            "hang_wide": {"base": "chin_up_hang", "upper_arm": {"abduction": -3}},
            "on_knuckles": {"base": "plank", "hold": {"knuckle": "floor", "ball": "floor"}},
            "bent_wrists": {"base": "plank", "hand": {"flexion": -90, "deviation": 20}},
            "under_the_bar": {"setup": "low_bar"},
        },
        "clips": {
            "up": {"setup": "pullup_bar", "keys": [[0.0, "hang_wide"], [1.0, "chin_up_top"], [2.0, "hang_wide"]]},
        },
    }  # fmt: skip
    (tmp_path / "his.json").write_text(json.dumps(motionfile.public_form(his)))
    said = []
    carry.write(tmp_path / "his.json", tmp_path / "hers.json", said.append)
    assert any("4 poses and 1 clips on the female body" in line for line in said), said
    hers = motionfile.load(tmp_path / "hers.json", strict=True)
    assert hers["body"] == "female" and set(hers["poses"]) == set(his["poses"]) and set(hers["clips"]) == {"up"}
    bar = hers["setups"]["low_bar"]["props"][0]
    size = bar["at"][1] / 2.0
    assert 0.9 < size < 0.95 and bar["radius"] == 0.014 and bar["length"] == pytest.approx(1.2 * size, abs=1e-6)
    assert hers["anchors"]["knuckle"]["joint"] == "forearm"
    assert hers["poses"]["on_knuckles"]["hold"] == {"knuckle": {"prop": "floor"}, "ball": {"prop": "floor"}}
    sk = pickle.loads((HERS / "model.pkl").read_bytes()).skeleton
    sk.body = "female"
    motion = pose.Motion(sk, [HERS / "motion.json", tmp_path / "hers.json"], anchors=anchors.load(sk))
    together = limits.Together(sk)
    past = together.excess_of(motion.local("bent_wrists")[0][None])[0]
    assert all(breach.by < 0.5 for breach in together.breaches(past) if breach.rule != limits.CONTACT)


@made
def test_her_body_leans_as_his_where_only_the_hands_hold_it(to_her):
    his = motionfile.load(ROOT / "motion" / "bars.json")
    clips = {"flag_lowering": his["clips"]["flag_lowering"]}
    his = {**his, "clips": clips, "poses": {key[1]: his["poses"][key[1]] for key in clips["flag_lowering"]["keys"]}}
    figures = [
        carry._playing(body, own, True) for body, own in zip(BODIES, (his, carry.carried(his, log=lambda _: None)))
    ]
    for name in his["poses"]:
        placed = [placing.place_pose(figure.m, figure.motion, name) for figure in figures]
        turned = [pose.world_matrices(figure.sk, *own)[1, :3, :3] for figure, own in zip(figures, placed)]
        apart = np.degrees(np.arccos(np.clip((np.trace(turned[0].T @ turned[1]) - 1) / 2, -1, 1)))
        assert apart < 7, (name, apart)


def test_the_command_writes_a_file_for_the_body_it_is_asked_for(tmp_path):
    (tmp_path / "hers.json").write_text(json.dumps({"body": "female", "poses": {"a": {"lift": 0.1}}}))
    command = [sys.executable, "-m", "pipeline", "carry", tmp_path / "hers.json", "--out", tmp_path / "again.json"]
    his, done = (
        subprocess.run([*command, "--body", body], cwd=ROOT, capture_output=True, text=True) for body in BODIES
    )
    assert his.returncode and "carry takes --body" in his.stderr
    assert not done.returncode and "hers.json on the female body" in done.stdout, done.stdout + done.stderr
    again = motionfile.load(tmp_path / "again.json", strict=True)
    assert again["body"] == "female" and again["poses"] == {"a": {"lift": 0.1}}


@made
def test_a_pose_the_same_on_both_sides_stays_so():
    poses = motionfile.load(HERS / "motion.json")["poses"]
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
    for name, setup in motion.setups.items():
        assert [prop.describe() for prop in setup.values()] == meta["setups"][name]["props"], name
    for name in ("plank", "chin_up_hang", "glute_bridge"):
        q, root = placing.place_pose(m, motion, name)
        assert root == pytest.approx(meta["poses"][name]["rootTranslation"], abs=1e-4), name
        for joint, rotation in meta["poses"][name]["rotations"].items():
            assert abs(q[m.skeleton.index(joint)] @ rotation) > 1 - 1e-6, (name, joint)


@made
def test_correcting_an_arm_turn_keeps_the_other_arm_hanging_by_gravity():
    with (HERS / "model.pkl").open("rb") as f:
        sk = pickle.load(f).skeleton
    with (build_of(BODIES[0]) / "model.pkl").open("rb") as f:
        source = pickle.load(f).skeleton
    bars = motionfile.load(ROOT / "motion" / "bars.json")
    keys = [[t, n, {}] for t, n, _ in bars["clips"]["flag_lowering"]["keys"]]
    poses = {}
    for _, name, _ in keys:
        written = bars["poses"][name]
        poses[name] = {k: written[k] for k in ("root", "upper_arm_r", "forearm_r")}
        poses[name]["hang"] = ["upper_arm_l"]
    data = {"poses": poses, "clips": {"free": {"keys": keys}}}
    original = pose.Motion(source, [data])
    motion = pose.Motion(sk, [{**data, "body": sk.body}])
    resolved = motion.replaced({name: motion.resolved(name) for name in poses})
    turns = carry._arm_turns(original, resolved, "free")
    assert turns and all(set(arms) == {"upper_arm_r"} for arms in turns.values())


@made
def test_the_arm_turn_stays_within_its_limits_between_held_keys():
    with (HERS / "model.pkl").open("rb") as f:
        sk = pickle.load(f).skeleton
    with (build_of(BODIES[0]) / "model.pkl").open("rb") as f:
        source = pickle.load(f).skeleton
    data = motionfile.load(ROOT / "motion" / "bars.json")
    name = "flag_lowering"
    original = pose.Motion(source, [data], anchors=anchors.load(source)).only([], [name])
    motion = pose.Motion(sk, [{**data, "body": sk.body}], anchors=anchors.load(sk)).only([], [name])
    rules = limits.Together(sk)
    turn = rules.terms.index(("arm_turn", ("upper_arm_r.turn",)))
    keys = [motion.angles(spec) for spec in motion.poses.values()]
    assert rules.excess(keys)[:, turn].max() < 0
    assert rules.excess_of(motion.sample(name)[1])[:, turn].max() > 0
    turns = carry._arm_turns(original, motion, name)
    changed = copy.deepcopy(motion.poses)
    for key, arms in turns.items():
        for arm, angle in arms.items():
            changed[key][arm]["rotation"] = angle
    adjusted = motion.replaced(changed)
    assert rules.excess_of(adjusted.sample(name)[1])[:, turn].max() <= limits.SLACK
    assert anchors.clip_holds(adjusted, name) == anchors.clip_holds(motion, name)
    assert carry._arm_turns(original, adjusted, name) == {}


@pytest.fixture(scope="module")
def support(tmp_path_factory):
    from pipeline import native
    from tests.test_fitting import KERNEL

    folder = tmp_path_factory.mktemp("supports")
    (folder / "supports.rs").write_text(
        KERNEL
        + """
#[unsafe(no_mangle)]
pub extern "C" fn at_rest(
    figure: &Figure, rules: &Rules, masses: &Masses, skin: &Skin, light: &Skin, task: &Task,
) -> f64 {
    let mut fit = Fit::of(figure, rules, masses, (skin, light), task);
    let at = fit.x.clone();
    fit.cost(&at)
}

#[unsafe(no_mangle)]
pub extern "C" fn floor(
    surface: &Skin,
    light: &Skin,
    region: Given<usize>,
    excluded: Given<usize>,
    matrices: Given<[[f64;4];3]>,
    mut out: Filled<[f64;6]>,
) {
    let mut floor = fitting::Floor { supports: &[0], excluded: &excluded, watched: Vec::new() };
    let support = fitting::Region::of(surface, &region);
    let mut ways = Vec::new();
    let (mut full, mut lite) = (tiles::Changes::default(),tiles::Changes::default());
    for (bones, row) in matrices.chunks_exact(matrices.len()/out.len()).zip(out.iter_mut()) {
        surface.shape(bones,&mut full);
        light.shape(bones,&mut lite);
        let light=&light.changed(&lite);
        let skin=&surface.changed(&full);
        tiles::ways_along(&[0.0,1.0,0.0],bones,&mut ways);
        let found = floor.watch(light,bones);
        let again = floor.watch(light,bones);
        let (low, _) = support.lowest(skin,&ways);
        let (vertex,off) = floor.offsets(light,&ways)
            .map(|(i,d)| (light.vertex[i] as f64,d.max(0.0)))
            .max_by(|a,b| a.1.total_cmp(&b.1)).unwrap_or((-1.0,0.0));
        *row = [f64::from(found),f64::from(again),floor.watched.len() as f64,vertex,off,low];
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn retries(
    skin: &Skin, matrices: Given<[[f64;4];3]>, floor: Given<[f64;30]>, mut out: Filled<[usize;3]>,
) {
    let around = vec![false;matrices.len()];
    let mut known = Vec::new();
    for row in out.iter_mut() {
        let extra = touching::sunk(skin, &matrices, &floor[0], &around, |_| touching::NEAR, |v| known.contains(&v));
        known.extend(extra.iter().map(|one| one.vertex));
        *row = [extra.len(), known.len(), known.first().copied().unwrap_or(usize::MAX)];
    }
}
"""
    )
    return lambda fn, *args: native.compiled("supports", fn, folder)(*args)


def _tiles(skin):
    from pipeline import tiles

    return tiles.skin(skin.V, skin.joints, skin.weights, skin.shaped)


def _floor(support, skin, light, base, skip, stack):
    result = np.empty((len(stack), 6))
    region = np.flatnonzero(skin.bound(base))
    excluded = np.flatnonzero(light.bound(skip))
    support("floor", _tiles(skin), _tiles(light), region, excluded, np.ascontiguousarray(stack[:, :, :3]), result)
    return result


def test_a_second_fit_of_the_same_pose_starts_from_the_original_contacts(support):
    from pipeline import shapes
    from tests.shapes import tiny_model

    full = tiny_model()
    layer = full.layers["muscles"]
    layer.V[:, 1] = 0.1
    layer.V[0, 1] = -0.003
    skin = _tiles(pose.Surface(full))
    matrices = np.tile(np.eye(4)[:3], (len(full.skeleton.names), 1, 1))
    original = skin.arrays["points"].copy()
    floor = np.array([shapes.numbers(None)])
    for _ in range(2):
        result = np.empty((2, 3), np.int64)
        support("retries", skin, matrices, floor, result)
        np.testing.assert_array_equal(result, [[1, 1, 0], [0, 1, 0]])
        np.testing.assert_array_equal(skin.arrays["points"], original)


def test_the_lighter_shell_clears_the_floor_away_from_its_supports(support):
    from tests.shapes import tiny_model

    full = tiny_model()
    sk, light = full.skeleton, copy.deepcopy(full)
    p = light.layers["muscles"].V
    sunk, clearance = 0.0015, 0.001
    p[0, 1], p[2, 1] = -4 * sunk, -2 * sunk
    skin, lite = pose.Surface(full), pose.Surface(light)
    matrices = np.tile(np.eye(4), (5, len(sk.names), 1, 1))
    heights = np.array([0, sunk, -sunk, 0, 0])
    matrices[:, 0, 1, 3] = heights
    matrices[-1, 2, 1, 3] = 3 * sunk
    result = _floor(support, skin, lite, (0,), (0, 1), matrices)
    np.testing.assert_array_equal(result[:, 0], [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(result[:, 1:4], np.tile([0, 1, 2], (5, 1)))
    np.testing.assert_allclose(result[:4, 4], (2 * sunk + clearance) / refit.DEEPER)
    assert result[-1, 4] == 0
    np.testing.assert_allclose(result[:, 5] / refit.HELD, heights / refit.HELD)
    held = _floor(support, skin, lite, (0,), (0, 1, 2), matrices)
    assert not held[:, :3].any()


def test_floor_support_tracks_a_new_lowest_point_inside_and_beyond_the_shortlist(support):
    from tests.shapes import tiny_model

    full = tiny_model()
    skin = pose.Surface(full)
    angles = np.radians([0, 0.1, -0.1, 180, 179.99, -90, 90, 0])
    stack = np.tile(np.eye(4), (len(angles), len(full.skeleton.names), 1, 1))
    stack[:, :, 1, 0] = np.sin(angles)[:, None]
    stack[:, :, 1, 1] = np.cos(angles)[:, None]
    result = _floor(support, skin, skin, (0, 2), (0, 2), stack)
    expected = [skin.along(M, [0, 1, 0]).min() for M in stack]
    np.testing.assert_allclose(result[:, 5], expected, atol=1e-14)


def test_the_contact_residual_uses_the_same_shaped_point_that_triggered_the_retry(support):
    from tests.test_forms import shaped, skeleton, turn

    sk = skeleton()
    m = shaped(sk)
    q = np.tile(pose.IDENTITY, (len(sk.names), 1))
    q[3] = turn([0, 0, 1], 60)
    M = pose.skin_matrices(sk, pose.world_matrices(sk, q))
    layer = m.layers["muscles"]
    point = int(np.flatnonzero(layer.shapes[:, 0, 1])[-1])
    layer.shapes[point, 0, 1] = -5
    other = int(np.flatnonzero(layer.shapes[:, 2, 1])[-1])
    layer.shapes[other, 2, 1] = -4
    expected = pose.skinned(layer, M)[point, 1]
    assert expected < 0
    q[4] = turn([0, 0, 1], -60)
    next_pose = pose.skin_matrices(sk, pose.world_matrices(sk, q))
    true_height = pose.skinned(layer, next_pose)[other, 1]
    assert true_height < 0
    skin = pose.Surface(m)
    result = _floor(support, skin, skin, (2, 4), (2, 4), np.array([M, next_pose]))
    np.testing.assert_array_equal(result[0, :4], [1, 0, 1, point])
    assert result[0, 4] == pytest.approx((0.001 - expected) / refit.DEEPER)
    assert result[1, 5] / refit.HELD == pytest.approx(true_height / refit.HELD)


male_models = pytest.mark.skipif(
    not all((build_of(BODIES[0]) / file).exists() for file in ("model.pkl", "lite.pkl")),
    reason="build the male body first",
)


@male_models
def test_paired_anchors_aim_to_touch_even_when_the_source_leaves_a_gap(support):
    from tests.test_fitting import laid

    full, light = (pickle.loads((build_of(BODIES[0]) / file).read_bytes()) for file in ("model.pkl", "lite.pkl"))
    him = refit.Figure(full, light, pose.Motion.of(full))
    name = "crunch_top"
    (touch,) = refit.touches(him, [name], [], set())
    touch.held, touch.watched, touch.floor = [], {}, ()
    fit = refit.Fit(him, [touch], [name], 1.0, him.sk.offsets[0])
    q, root = placing.place_pose(full, him.motion, name)
    world = pose.world_matrices(him.sk, q, root)
    named = him.motion.anchors
    expected = [named["fingertip" + s].point(world) - named["head_side" + s].point(world) for s in ("_r", "_l")]
    assert np.linalg.norm(expected) > 0
    matrices = pose.skin_matrices(him.sk, world)
    got = [sum(matrices[j, :3] @ share for j, share in parts) - aim for parts, aim, _ in fit.linked(touch, align=True)]
    np.testing.assert_allclose(np.sort(np.ravel(got)), np.sort(np.ravel(expected)))
    together = support("at_rest", *laid(him), fit._task(align=True))
    touch.joined = []
    apart = support("at_rest", *laid(him), fit._task(align=True))
    assert 2 * (together - apart) == pytest.approx((np.linalg.norm(expected) / refit.HELD) ** 2)


@male_models
def test_the_fit_keeps_the_pin_at_the_start_of_the_hold():
    full, light = (pickle.loads((build_of(BODIES[0]) / file).read_bytes()) for file in ("model.pkl", "lite.pkl"))
    him = refit.Figure(full, light, pose.Motion.of(full))
    touches = refit.touches(him, [], ["push_up"], set())
    assert len(touches) == len(him.motion.clips["push_up"]["keys"])
    for side in ("_l", "_r"):
        pin = [point for t in touches for n, point, fixes, _ in t.held if n == "ball" + side and fixes is None]
        assert len(pin) == len(touches)
        for point in pin[1:]:
            np.testing.assert_array_equal(point, pin[0])


@male_models
def test_the_sole_is_levelled_only_with_heel_and_ball_on_the_floor(support):
    from pipeline import limbs
    from tests.test_fitting import laid

    full, light = (pickle.loads((build_of(BODIES[0]) / file).read_bytes()) for file in ("model.pkl", "lite.pkl"))
    him = refit.Figure(full, light, pose.Motion.of(full))
    stance, toes, bent, kneeling = refit.touches(
        him, ["doorway_stretch", "plank", "squat_bottom", "half_kneeling_stretch"], [], set()
    )
    assert stance.soles == (("heel_r", "ball_r"), ("heel_l", "ball_l"))
    assert not (toes.soles or bent.soles or kneeling.soles)
    fit = refit.Fit(him, [stance], [stance.pose], 1.0, him.sk.offsets[0])
    world = pose.world_matrices(him.sk, *placing.place_pose(full, him.motion, stance.pose))
    with_soles = support("at_rest", *laid(him), fit._task(align=True))
    soles = stance.soles
    stance.soles = ()
    without = support("at_rest", *laid(him), fit._task(align=True))
    expected = []
    for heel, ball in soles:
        across = limbs.across(him.sk, him.motion.anchors[heel], him.motion.anchors[ball])
        joint = him.motion.anchors[heel].joint
        expected.append(np.degrees(np.arcsin(world[joint, 1, :3] @ across)) / refit.TURN)
    assert 2 * (with_soles - without) == pytest.approx(np.sum(np.square(expected)), abs=1e-10)
