import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import (
    anchors,
    build,
    check_run,
    export_glb,
    fixtures,
    forms,
    kept,
    meshops,
    model,
    placing,
    pose,
    props,
    rig,
    runtime,
    stages,
    stretch,
    verify,
)
from pipeline.anchors import Anchor
from pipeline.checks import body, files, first_worst, holds, lengths, worse
from pipeline.props import Prop
from tests.shapes import INFO, _muscles, box, chain_skeleton, tiny_model


def test_highlight_fraction_counts_red_also_under_the_xray_veil():
    image = np.full((10, 10, 3), (150, 152, 158), np.uint8)
    image[:3] = (214, 48, 38)
    image[3:5] = (167, 58, 52)
    image[5:6] = (232, 226, 205)
    assert verify.highlight_fraction(image) == 0.5


def test_usdchecker_that_prints_nothing_fails_its_check(monkeypatch):
    monkeypatch.setattr(files.shutil, "which", lambda _: "usdchecker")
    monkeypatch.setattr(files.subprocess, "run", lambda *_, **__: SimpleNamespace(returncode=1, stdout="", stderr=""))
    monkeypatch.setattr(files, "with_full", lambda kind: [])
    ok, detail = files.check_usd_checker()
    assert ok is False and detail.startswith("no output") and "failed: " in detail


RAMPS = {"drives": {"light": [255, 252, 135], "full": [240, 100, 0]},
         "assists": {"light": [255, 252, 135], "full": [250, 180, 80]},
         "holds": {"light": [255, 252, 135], "full": [250, 245, 40]},
         "stretched": {"light": [125, 180, 250], "full": [44, 114, 194]}}  # fmt: skip
RED = (214, 48, 38)


def role_picture(paint):
    image = np.full((100, 100, 3), (242.0, 242.0, 244.0))
    image[90:, :] = (232, 226, 205)
    image[:, 90:] = (150, 152, 158)
    corners = {"drives": (0, 0), "assists": (0, 45), "holds": (45, 0), "stretched": (45, 45)}
    for role, color in paint.items():
        y, x = corners[role]
        shade = np.linspace(1.0, 0.42 * 0.6, 30)[None, :, None]
        square = np.asarray(color, float) * shade * np.ones((30, 1, 1))
        square[:6, :6] = square[:6, :6] * 0.6 + 255 * 0.4
        image[y : y + 30, x : x + 30] = square
    return image.round().astype(np.uint8)


def shares(paint, intensity):
    colors = {role: [fixtures.role_color(RAMPS, role, i)] for role, i in intensity.items()}
    return verify.role_shares(role_picture(paint), colors, dict.fromkeys(intensity, 900), RED)


def test_each_role_shows_in_its_hue_however_its_colour_is_lit():
    intensity = {"drives": 0.8, "assists": 0.5, "holds": 0.3, "stretched": 0.1}
    paint = {role: fixtures.role_color(RAMPS, role, i) for role, i in intensity.items()}
    got = shares(paint, intensity)
    assert set(got) == {("drives",), ("assists",), ("holds",), ("stretched",)}
    for shown, wanted in got.values():
        assert wanted == 900 and 0.95 <= shown / wanted <= 1.0


def test_a_picture_without_a_role_or_with_a_role_in_another_colour_fails():
    intensity = {"drives": 0.8, "assists": 0.5, "holds": 0.3, "stretched": 0.4}
    right = {role: fixtures.role_color(RAMPS, role, i) for role, i in intensity.items()}
    low, high = verify.ROLE_SHARE

    def judged(paint):
        return {roles[0]: shown / wanted for roles, (shown, wanted) in shares(paint, intensity).items()}

    without_stretch = judged({**right, "stretched": (150, 152, 158)})
    assert without_stretch["stretched"] < 0.1 < low and low <= without_stretch["drives"] <= high
    swapped = judged({**right, "drives": right["assists"]})
    assert swapped["drives"] < 0.1 and swapped["assists"] > high
    assert all(share < 0.1 for share in judged({}).values())


def test_roles_that_meet_in_their_light_colour_count_together():
    faint = fixtures.role_color(RAMPS, "holds", 0.05)
    got = shares({"drives": faint, "holds": faint}, {"drives": 0.0, "holds": 0.05})
    assert list(got) == [("drives", "holds")]
    shown, wanted = got[("drives", "holds")]
    assert wanted == 1800 and 0.95 <= shown / wanted <= 1.0


def test_the_view_of_a_shot_counts_the_pixels_a_role_covers_and_what_hides_it():
    m = tiny_model()
    shot = {"view": {"azimuth": 0, "elevation": 0}, "frame": {"center": [0.0, 0.45, 0.0], "height": 1.0}}
    half = np.array([0.005, 0.005, 0.0])
    assert verify.role_view(m, REST, half, {128: "drives"}, shot, (100, 100)) == {"drives": 900}
    assert verify.role_view(m, REST, half, {}, shot, (100, 100)) == {}
    board = Prop("board", "box", (0.0, 0.2025, 0.1), size=(0.3, 0.405, 0.02))
    assert verify.role_view(m, REST, half, {128: "drives"}, shot, (100, 100), [board]) == {"drives": 500}
    shot["view"]["azimuth"] = 180
    assert verify.role_view(m, REST, half, {128: "drives"}, shot, (100, 100), [board]) == {"drives": 900}


def bent_path():
    sk = chain_skeleton()
    return sk, stretch._with_wraps(sk, [(0, np.array([0.0, 0.1, -0.02])), (1, np.array([0.03, 0.32, -0.015]))])


def bent(degrees):
    q = REST.copy()
    q[1] = pose.quat((1, 0, 0), degrees)
    return q


def jumps(sk, points, rest, Q, ratio):
    n = len(Q) - 1
    return verify.jumps(sk, [points], [rest], Q, np.arange(n), np.zeros(n, int), ratio[:-1], ratio[1:])


def test_a_bend_that_turns_the_side_square_to_the_path_lengthens_it_without_a_jump():
    sk, points = bent_path()
    rest = stretch.length(sk, points)
    ratio = {d: stretch.length(sk, points, bent(d)) / rest for d in range(-150, 151, 5)}
    bends = list(range(-150, 151, 5))
    turned, found = np.array([bent(d) for d in bends]), np.array([ratio[d] for d in bends])
    assert jumps(sk, points, rest, turned, found) == []
    assert np.abs(np.diff(found)).max() > verify.JUMP
    fine = [stretch.length(sk, points, bent(d)) / rest for d in np.arange(0, 150.01, 0.25)]
    assert np.abs(np.diff(fine)).max() < 0.01 and ratio[150] > 1.1


def test_a_jump_is_found_where_it_happens_and_a_steep_smooth_change_is_none():
    sk, points = bent_path()
    along = stretch.Paths(sk, [points])

    def stepped(Q):
        degrees = np.degrees(2 * np.arctan2(Q[:, 1, 0], Q[:, 1, 3]))
        ratio = along.lengths(Q)[:, 0] / along.rest[0] + np.where(degrees > 40, 0.3, 0.0)
        return lambda of, rows: ratio[rows]

    turned = np.array([bent(d) for d in (25, 35, 45, 55)])
    ratio = stepped(turned)(0, np.arange(4))
    ((way, t, size),) = lengths.leaps(stepped, turned, np.arange(3), np.zeros(3, int), ratio[:-1], ratio[1:])
    assert way == 1 and 35 + 10 * t == pytest.approx(40, abs=1e-3) and size == pytest.approx(0.3, abs=1e-3)
    once = np.array([bent(0), bent(-150)])
    ratio = along.lengths(once)[:, 0] / along.rest[0]
    assert abs(ratio[1] - ratio[0]) > 0.15 and jumps(sk, points, along.rest[0], once, ratio) == []


def _longer_past(degrees, monkeypatch):
    measure = stretch.Paths._measure

    def stepped(own, Q, pairs, out):
        measure(own, Q, pairs, out)
        longer = np.where(np.degrees(2 * np.arctan2(np.abs(Q[:, 1, 0]), Q[:, 1, 3])) > degrees, 1.3, 1.0)
        out *= longer[pairs[:, 0]] if len(pairs) else longer[:, None]

    monkeypatch.setattr(stretch.Paths, "_measure", stepped)


def test_the_stretch_check_fails_a_jump_in_a_clip_or_a_sweep_and_a_stand_that_is_not_at_ease(tmp_path, monkeypatch):
    sk, points = bent_path()
    meta = {"structures": [{"id": "m", "attachments": stretch.describe(sk, {"m": points})["m"]}]}
    monkeypatch.setattr(lengths, "_metadata", lambda: meta)
    monkeypatch.setattr(kept, "build_of", lambda body: tmp_path)
    monkeypatch.setattr(lengths.rays, "sweeps", lambda motion: {"j1.flexion -150": bent(-150)})
    monkeypatch.setenv("PIPELINE_JOBS", "1")
    clip = {"name": "bend", "rotations": np.array([bent(d) for d in range(0, 151, 5)])}
    path = tmp_path / "motion.yaml"

    def check(stand):
        path.write_text(f"poses:\n  rest: {{public: true}}\n  stand: {stand}\n")
        return verify.check_stretch(tiny_model(), [clip], pose.Motion(sk, path), log=lambda *_: None)

    ok, detail = check("{public: true}")
    assert ok and "jumps: 0 in clip frames, 0 in sweeps" in detail, detail
    ok, detail = check("{j1: {flexion: 150}}")
    assert not ok and detail.startswith("pose stand lengthens m past 1.1;")
    _longer_past(100, monkeypatch)
    monkeypatch.setattr(kept, "build_of", lambda body: tmp_path / "stepped")
    ok, detail = check("{public: true}")
    assert not ok and detail.startswith("jump: m +0.")
    assert "jumps: 1 in clip frames, 1 in sweeps" in detail and "at bend frame 20.00" in detail, detail


def test_the_stretch_check_of_a_motion_file_judges_its_poses_clips_and_mirror_images_not_the_models_sweeps(
    tmp_path, monkeypatch
):
    sk, points = bent_path()
    monkeypatch.setattr(kept, "build_of", lambda body: tmp_path)
    monkeypatch.setattr(lengths.rays, "sweeps", lambda motion: pytest.fail("the sweeps are the model's"))
    monkeypatch.setenv("PIPELINE_JOBS", "1")
    clip = {"name": "bend", "rotations": np.array([bent(d) for d in range(0, 151, 5)])}
    path = tmp_path / "motion.yaml"
    path.write_text("poses:\n  stand: {j1: {flexion: 150}}\n")
    motion = pose.Motion(sk, path)

    def check():
        return verify.check_stretch(tiny_model(), [clip], motion, lambda *_: None, {"m": points}, ["stand"])

    ok, detail = check()
    assert ok and detail.startswith("1 poses, 31 clip frames, 1 paths;"), detail
    assert "at ease" not in detail and "sweeps" not in detail and not (tmp_path / "verify").exists()
    with monkeypatch.context() as tighter:
        tighter.setattr(lengths, "STRETCH_BOUNDS", (0.9, 1.05))
        ok, detail = check()
        assert not ok and detail.startswith("m in pose stand 1.") and "outside (0.9, 1.05)" in detail
    _longer_past(100, monkeypatch)
    ok, detail = check()
    assert not ok and detail.startswith("jump: m +0.") and "at bend frame 20.00" in detail, detail
    assert "jumps: 1 in clip frames (" in detail


def test_the_stretch_check_of_a_motion_file_of_clips_alone_judges_its_clips(tmp_path, monkeypatch):
    sk, points = bent_path()
    monkeypatch.setattr(kept, "build_of", lambda body: tmp_path)
    monkeypatch.setenv("PIPELINE_JOBS", "1")
    clip = {"name": "bend", "rotations": np.array([bent(d) for d in range(0, 151, 5)])}
    path = tmp_path / "motion.yaml"
    path.write_text("poses:\n  stand: {j1: {flexion: 150}}\n")
    motion = pose.Motion(sk, path)

    ok, detail = verify.check_stretch(tiny_model(), [clip], motion, lambda *_: None, {"m": points}, [])
    assert ok and detail.startswith("0 poses, 31 clip frames, 1 paths;"), detail


def test_contacts_notice_a_structure_that_sinks_into_its_neighbour():
    sk = chain_skeleton()
    parts = [(box((-0.05, 0.0, -0.05), (0.05, 0.6, 0.05)), 0), (box((0.052, 0.0, -0.05), (0.15, 0.6, 0.05)), 1)]
    V = np.concatenate([v for (v, _), _ in parts])
    F = np.concatenate([f + 8 * k for k, ((_, f), _) in enumerate(parts)])
    joints = np.zeros((16, 4), np.uint16)
    joints[8:, 0] = 1
    weights = np.zeros((16, 4), np.float32)
    weights[:, 0] = 1.0
    cell = np.repeat([128, 130], 8).astype(np.uint16)
    shade = np.ones(16, np.float32)
    normals = np.zeros((16, 3), np.float32)
    layer = model.Layer("muscles", V.astype(np.float32), normals, model.uv_for(cell, shade), joints, weights,
                        F.astype(np.uint32), cell, shade)  # fmt: skip
    contacts = verify.Contacts(model.Model(sk, {"muscles": layer}, []))
    assert len(contacts.a) == 8
    rest = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    assert not contacts.crossed(rest).any()
    turned = rest.copy()
    turned[1] = pose.quat((0, 0, 1), 4)
    assert (contacts.crossed(turned) > verify.CROSSING).sum() >= 2


def armed_trunk():
    axes = {"trunk": {}, "arm": {}, "forearm": {"flexion": np.array([0.0, 0.0, 1.0])}}
    positions = np.array([[0.0, 0.0, 0.0], [0.17, 0.55, 0.0], [0.17, 0.3, 0.0]])
    config = {"limbs": {"arm": {"joined": 0.0}}}
    sk = rig.Skeleton(["trunk", "arm", "forearm"], [-1, 0, 1], positions, axes, {}, np.arange(3), config)
    parts = [((-0.1, 0.0, -0.06), (0.1, 0.6, 0.06)), ((0.15, 0.32, -0.02), (0.19, 0.55, 0.02))]
    parts.append(((0.15, 0.05, -0.02), (0.19, 0.28, 0.02)))
    Vs, Fs, Js = [], [], []
    for joint, (lo, hi) in enumerate(parts):
        V, F = box(lo, hi)
        grid = np.array([[a, b, c] for a in np.linspace(0, 1, 21) for b in np.linspace(0, 1, 21) for c in (0.0, 1.0)])
        faces = np.concatenate([lo + np.roll(grid, k, 1) * np.subtract(hi, lo) for k in range(3)])
        Fs.append(F + sum(len(v) for v in Vs))
        Vs.append(np.concatenate([V, faces]))
        Js.append(np.full(len(Vs[-1]), joint))
    V = np.concatenate(Vs)
    joints = np.zeros((len(V), 4), np.uint16)
    joints[:, 0] = np.concatenate(Js)
    weights = np.zeros((len(V), 4), np.float32)
    weights[:, 0] = 1.0
    cell, shade = np.where(joints[:, 0] > 0, 130, 128).astype(np.uint16), np.ones(len(V), np.float32)
    layer = model.Layer("muscles", V.astype(np.float32), V.astype(np.float32), model.uv_for(cell, shade), joints,
                        weights, np.concatenate(Fs).astype(np.uint32), cell, shade)  # fmt: skip
    return model.Model(sk, {"muscles": layer}, [])


def test_a_forearm_swung_into_the_trunk_is_measured_and_fails_the_check(tmp_path):
    m = armed_trunk()
    limbs = verify.Limbs(m)
    lower = limbs.parts["lower"]
    assert lower.any() and np.array_equal(limbs.parts["upper"], ~lower) and (~lower).any()
    rest = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    assert limbs.depth(rest).max() < 1e-3
    inward = rest.copy()
    inward[2] = pose.quat((0, 0, 1), -35)
    depth = limbs.depth(inward)
    assert np.isclose(depth[lower].max(), 0.06, atol=0.004) and depth[~lower].max() < 1e-3
    path = tmp_path / "motion.yaml"
    path.write_text("poses:\n  rest: {public: true}\n  reach: {forearm: {flexion: -35}}\n")
    ok, detail = verify.check_limbs(m, [], pose.Motion(m.skeleton, path))
    assert not ok and detail.startswith("pose reach, a limb 6") and "mm in the trunk (limit 12)" in detail


@pytest.mark.parametrize(("trunk", "arm"), [(0, -0.09), (0.09, 0), (0.09, 0.09)])
def test_depth_follows_shapes_on_both_sides_of_the_gap(trunk, arm):
    """The upper arm is 5 cm from the trunk. Moving them together keeps the gap."""
    m = armed_trunk()
    layer = m.layers["muscles"]
    rest = np.tile(pose.IDENTITY, (3, 1))
    bent = rest.copy()
    bent[2] = pose.quat((0, 0, 1), 15)
    poses = np.stack([rest, bent])[:, 2:3]
    drive = forms.Form.of("arm", m.skeleton, ["forearm"], poses, np.array([[0.0], [1.0]]))
    layer.drive = forms.Forms([drive])
    layer.shapes = np.zeros((len(layer.V), 1, 3))
    layer.shapes[:, 0, 0] = np.where(layer.cell == 128, trunk, arm)
    limbs = verify.Limbs(m)
    upper = limbs.parts["upper"]
    assert limbs.depth(rest).max() < 1e-3
    assert limbs.depth(bent)[upper].max() == pytest.approx(max(trunk - arm - 0.05, 0), abs=0.004)


def test_a_limb_is_read_by_structures_of_the_trunk_where_their_tissue_keeps_its_distance():
    m = armed_trunk()
    layer = m.layers["muscles"]
    beside = np.flatnonzero((layer.cell == 128) & (layer.V[:, 0] > 0.099))
    layer.joints[beside, 1], layer.weights[beside, :2] = 1, (0.6, 0.4)
    layer.cell[beside[::7]] = 130
    limbs = verify.Limbs(m)
    assert set(layer.cell[limbs.trunk]) == {128}
    assert limbs.reach < 40 * limbs.grid.h
    limbs.depth_field, limbs.corner = np.full(np.add(limbs.depth_field.shape, 80), 0.05), np.subtract(limbs.corner, 40)
    q = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    near = limbs.depth(q) == 0.05
    assert near.sum() > 1000
    q[1] = pose.quat((0, 1, 0), 180)
    assert (limbs.depth(q)[near] == 0).all()


def test_a_body_that_cannot_be_filled_is_refused_not_taken_for_a_hollow_one():
    m = armed_trunk()
    closed = m.layers["muscles"]
    opened = model.Model(m.skeleton, {"muscles": dataclasses.replace(closed, F=closed.F[1:])}, [])
    with pytest.raises(ValueError, match="cannot be filled: its surface has 3 open"):
        verify.Limbs(opened)
    assert verify.Limbs(opened, m).depth(np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))).max() < 1e-3
    twice = dataclasses.replace(closed, F=np.concatenate([closed.F, closed.F + len(closed.V)]),
                                V=np.concatenate([closed.V, closed.V * np.float32(0.999)]))  # fmt: skip
    with pytest.raises(ValueError, match="cannot be filled: the lattice holds"):
        body.solid(model.Model(m.skeleton, {"muscles": twice}, []), 0.004)


def test_some_of_the_faces_are_judged_as_among_all():
    m, rng = armed_trunk(), np.random.default_rng(2)
    sk, layer = m.skeleton, m.layers["muscles"]
    layer.joints[:, 1] = rng.integers(0, len(sk.names), len(layer.V))
    layer.weights[:, 0] = 1 - (share := rng.uniform(0, 0.4, len(layer.V)) * (rng.uniform(size=len(layer.V)) < 0.3))
    layer.weights[:, 1] = share
    faces, q = body.Faces(m), np.tile(pose.IDENTITY, (12, len(sk.names), 1))
    for frame, turns in zip(q, rng.uniform(-140, 140, (12, len(sk.names)))):
        frame[1:] = [pose.quat((1, 0, 0) if j % 2 else (0, 0, 1), a) for j, a in enumerate(turns[1:])]
    stack = pose.skin_matrices(sk, pose.world_matrices(sk, q))
    beside = faces.between([len(sk.names) - 1])
    assert 0 < beside.sum() < len(beside)
    folded = faces.only(beside)(stack)
    for (distorted, flipped, _), (its_distorted, its_flipped, _) in zip(faces(stack), folded, strict=True):
        assert np.array_equal(distorted[beside], its_distorted) and np.array_equal(flipped[beside], its_flipped)
    assert any(distorted.any() for distorted, *_ in folded)


def test_limits_hold_keeps_an_upper_arm_out_of_the_trunk_at_the_ends_of_its_own_rotations(tmp_path):
    m = armed_trunk()
    m.skeleton.axes["arm"]["abduction"] = np.array([0.0, 0.0, 1.0])
    together = ranged(m.skeleton, tmp_path, "  arm:\n    abduction: {limit: [-40, 10], easy: [-20, 5]}\n")
    path = tmp_path / "motion.yaml"
    path.write_text("poses:\n  rest: {public: true}\n")
    motion = pose.Motion(m.skeleton, path)
    assert verify.check_limits(m, motion, together=together)[0]
    ok, detail = verify.check_limits(m, motion, limbs=verify.Limbs(m), together=together)
    assert not ok and detail.startswith("upper arm ") and "mm in the trunk at arm.abduction -40 (limit 36);" in detail


def ranged(skeleton, tmp_path, ranges, more=""):
    from pipeline import limits

    path = tmp_path / "limits.yaml"
    path.write_text(f"limits:\n{ranges}{more}", encoding="utf-8")
    return limits.Together(skeleton, path)


def test_a_key_pose_outside_the_range_of_motion_is_found_public_or_not(tmp_path):
    sk = chain_skeleton()
    path = tmp_path / "motion.yaml"
    path.write_text(
        "poses:\n  rest: {public: true}\n  far: {j1: {flexion: 70}}\n"
        "clips:\n  nod:\n    keys:\n      - [0.0, rest]\n      - [1.0, far]\n"
    )
    motion = pose.Motion(sk, path)
    together = ranged(sk, tmp_path, "  j1:\n    flexion: {limit: [-10, 60], easy: [0, 40]}\n")
    assert verify.outside_limits(motion, together) == ["pose far: j1.flexion 70 outside -10..60"]
    _, frames, _ = motion.sample("nod")
    clip = {"name": "nod", "rotations": frames}
    assert verify.outside_limits(motion, together, clips=[clip])[1:] == [
        "clip nod frame 30: j1.flexion 10.0 past its range"
    ]


def test_a_pose_and_a_frame_that_break_a_rule_between_two_rotations_are_named_by_it(tmp_path):
    sk = chain_skeleton()
    path = tmp_path / "motion.yaml"
    path.write_text(
        "poses:\n  rest: {public: true}\n  both: {j1: {flexion: 50}, j2: {flexion: 50}}\n"
        "clips:\n  nod:\n    keys:\n      - [0.0, rest]\n      - [1.0, both]\n"
    )
    motion = pose.Motion(sk, path)
    ranges = "".join(f"  {j}:\n    flexion: {{limit: [-10, 60], easy: [0, 40]}}\n" for j in ("j1", "j2"))
    rule = "together:\n  locked: {of: j1.flexion, max: {limit: 60, per: {j2.flexion: -1}}}\n"
    together = ranged(sk, tmp_path, ranges, rule)
    _, frames, _ = motion.sample("nod")
    assert verify.outside_limits(motion, together, clips=[{"name": "nod", "rotations": frames}]) == [
        "pose both: j1.flexion 40.0 past its end by locked",
        "clip nod frame 30: j1.flexion 40.0 past its end by locked",
    ]


def test_limits_hold_poses_the_end_a_rotation_reaches_alone_and_the_end_it_reaches_with_the_others(tmp_path):
    m = tiny_model()
    m.skeleton.axes["j1"]["rotation"] = np.array([0.0, 1.0, 0.0])
    ranges = """  j1:
    flexion: {limit: [-10, 120], easy: [0, 90]}
    rotation: {limit: [-30, 40], easy: [-25, 30]}
"""
    turns = "together:\n  bent: {of: j1.rotation, by: j1.flexion, at: [0, 90], max: {limit: [10, 40]}}\n"
    together = ranged(m.skeleton, tmp_path, ranges, turns)
    ends, missed = body.range_ends(together)
    assert not missed and list(ends) == ["j1.flexion -10", "j1.flexion 120", "j1.rotation -30", "j1.rotation 10",
                                         "j1.rotation 40 with flexion 90"]  # fmt: skip
    never = ranged(m.skeleton, tmp_path, ranges, "together:\n  locked: {of: j1.rotation, max: {limit: 10}}\n")
    assert body.range_ends(never)[1] == ["no pose reaches j1.rotation 40"]
    path = tmp_path / "motion.yaml"
    path.write_text("poses:\n  rest: {public: true}\n")
    motion = pose.Motion(m.skeleton, path)
    ok, detail = verify.check_limits(m, motion, together=never)
    assert not ok and detail.startswith("no pose reaches j1.rotation 40; ")


REST = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
HAND = Anchor("hand", joint=2, offset=(0.0, 0.3, 0.0), region=(2,))
BASE = Anchor("base", region=(0,))
BAR = Prop("bar", "cylinder", (0.0, 2.0, 0.0), axis="x", radius=0.05, length=1.0)


def against(root, setup, held, solid=False):
    m = tiny_model()
    closed, world = judged.Figure(pose.Surface(m)), pose.world_matrices(m.skeleton, REST, root)
    given = holds.Against(m, closed=closed if solid else None), world[None], [({p.id: p for p in setup}, held)]
    return verify.against_props(*given)[0]


def test_the_surface_poses_every_vertex_as_linear_blend_skinning_does():
    m = tiny_model()
    layer = m.layers["muscles"]
    layer.joints[:, 1] = 1
    layer.weights[:, :2] = np.linspace(0.0, 1.0, len(layer.V))[:, None] * [1, -1] + [0, 1]
    q = REST.copy()
    q[1] = pose.quat((1, 0, 0), 30.0)
    matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q, (0.1, 0.2, 0.3)))
    expected = pose.skin(layer.V.astype(np.float64), layer.joints, layer.weights, matrices)
    assert np.abs(pose.Surface(m).posed(matrices) - expected).max() < 1e-12


def test_a_figure_hanging_on_its_bar_touches_it_and_nothing_else():
    worst, beyond = against([0, 1.1, 0], [BAR], [(HAND, BAR.target(), "bar")])
    assert not beyond and max(metres for metres, _ in worst.values()) < 1e-9


def test_a_bar_that_is_off_shows_as_an_anchor_off_its_target():
    higher = Prop("bar", "cylinder", (0.0, 2.01, 0.0), axis="x", radius=0.05, length=1.0)
    worst, _ = against([0, 1.1, 0], [higher], [(HAND, higher.target(), "bar")])
    assert np.isclose(worst["miss"][0], 0.01) and worst["miss"][1] == "hand off bar"
    assert worst["miss"][0] > verify.HOLD_LIMITS["miss"]
    thin = Prop("bar", "cylinder", (0.0, 2.0, 0.0), axis="x", radius=0.02, length=1.0)
    worst, _ = against([0, 1.1, 0], [thin], [(HAND, thin.target(), "bar")])
    assert np.isclose(worst["gap"][0], 0.03) and worst["gap"][1] == "hand from bar"
    worst, beyond = against([0.6, 1.1, 0], [BAR], [(HAND, BAR.target(), "bar")])
    assert beyond == ["hand beyond the end of bar"] and worst["miss"][0] < 1e-9


@pytest.mark.parametrize("on", ["floor", "pin"])
def test_a_held_place_may_slide_but_never_jump(on):
    named = {"foot": Anchor("foot", joint=0, region=(0,))}
    held = [{"time": 0.0, "hold": anchors.described({"foot": on}, named, {}, "here")}]

    def checked(jump):
        root, values = np.outer(0.015 * np.arange(30) + jump * (np.arange(30) > 12), [1, 0, 0]), {}
        clip = "slide", np.tile(REST, (30, 1, 1)), root, held, None, False
        _, detail = verify.check_anchors(tiny_model(), named, {}, [], [clip], values=values)
        return values["clip slide"]["jump"], "foot jumps by" in detail

    even, sudden = checked(0.0), checked(0.035)
    assert even[0] < 1e-9 and np.isclose(sudden[0], 0.035) and (even[1], sudden[1]) == (False, True)


def test_a_body_inside_a_prop_or_the_floor_shows_as_sunk_and_as_pressed_where_it_is_held():
    shelf = Prop("shelf", "box", (0.0, 0.0, 0.0), size=(0.3, 0.06, 0.3))
    worst, _ = against([0, 0, 0], [shelf], [])
    assert np.isclose(worst["sunk"][0], 0.03) and worst["sunk"][1] == "into shelf"
    assert worst["sunk"][0] > verify.HOLD_LIMITS["sunk"] and worst["pressed"][0] == 0
    worst, _ = against([0, 0, 0], [shelf], [(BASE, shelf.target(), "shelf")])
    assert np.isclose(worst["pressed"][0], 0.03) and worst["sunk"][0] == 0
    assert np.isclose(worst["miss"][0], 0.03) and worst["miss"][1] == "base off shelf"
    worst, _ = against([0, -0.01, 0], [], [])
    assert np.isclose(worst["sunk"][0], 0.01) and worst["sunk"][1] == "into floor"
    worst, _ = against([0, -0.01, 0], [], [(BASE, props.floor(), "floor")])
    assert np.isclose(worst["pressed"][0], 0.01) and worst["sunk"][0] == 0


@pytest.mark.parametrize("prop", [BAR, Prop("bent", "cylinder", (0, 2, 0.1), axis="x", radius=0.02, length=1, bend=0.1),
                                  Prop("post", "cylinder", (0.5, 1, 0), axis="y", radius=0.05, length=2, bend=0.1),
                                  Prop("shelf", "box", (0, 0.5, 0.1), size=(0.3, 0.06, 0.4))])  # fmt: skip
def test_a_point_anywhere_inside_a_prop_is_measured_as_deep_as_the_prop_says(prop):
    low, high = prop.bounds()
    P = np.random.default_rng(0).uniform(low - 0.1, high + 0.1, (2000, 3))
    sk, one = chain_skeleton(), np.zeros((3, 3))
    m = _muscles(sk, one, np.array([[0, 1, 2]]), one, np.zeros(3, int))
    depth, worlds = -prop.distance(P), pose.world_matrices(sk, np.tile(REST, (len(P), 1, 1)), P)
    assert (depth > 0).sum() > 20
    found = verify.against_props(holds.Against(m), worlds, [({prop.id: prop}, ())] * len(P))
    for (worst, _), deep, under in zip(found, depth, -P[:, 1]):
        assert worst["sunk"][0] == pytest.approx(max(deep, under, 0), abs=1e-12)
        assert deep <= max(under, 0) or worst["sunk"][1] == f"into {prop.id}"


def through(root, setup, held=()):
    return against(root, setup, list(held), solid=True)[0]


def test_a_bar_through_the_column_between_its_points_shows_from_the_bar():
    thin = Prop("bar", "cylinder", (0.0, 0.3, 0.0), axis="x", radius=0.014, length=0.3)
    assert against([0, 0, 0], [thin], [])[0]["sunk"][0] == 0
    worst = through([0, 0, 0], [thin])
    assert np.isclose(worst["sunk"][0], 0.064) and worst["sunk"][1] == "bar into j0"
    beside = Prop("bar", "cylinder", (0.0, 0.3, 0.062), axis="x", radius=0.014, length=0.3)
    assert through([0, 0, 0], [beside])["sunk"][0] == 0
    post = Prop("post", "box", (0.13, 0.25, 0.13), size=(0.2, 0.2, 0.2))
    assert against([0, 0, 0], [post], [])[0]["sunk"][0] == 0
    worst = through([0, 0, 0], [post])
    assert np.isclose(worst["sunk"][0], 0.02) and worst["sunk"][1] == "post into j0"


def test_rounding_alone_never_changes_which_place_is_named_while_the_worst_value_is_kept():
    held = worse((0.2, "first"), 0.2 + 1e-12, "second")
    assert held == (0.2 + 1e-12, "first") and worse(held, 0.1, "third") == held
    assert worse(held, 0.3, "third") == (0.3, "third")
    assert first_worst(np.array([0.1, 0.3, 0.3 + 1e-12, 0.2])) == 1
    assert first_worst(np.array([[0.1, 0.4], [0.1 + 1e-12, 0.5]]), axis=0).tolist() == [0, 1]


def test_a_bar_through_a_held_part_counts_as_pressed_in():
    thin = Prop("bar", "cylinder", (0.0, 0.7, 0.0), axis="x", radius=0.014, length=0.3)
    worst = through([0, 0, 0], [thin], [(HAND, thin.target(), "bar")])
    assert np.isclose(worst["pressed"][0], 0.064) and worst["pressed"][1] == "bar into j2 where it holds"
    assert worst["sunk"][0] == 0


def built(tmp_path, monkeypatch, bar=BAR, more=(), last_turned=0.0):
    m = tiny_model()
    sk = m.skeleton
    rotations = np.array([REST.copy() for _ in range(5)])
    rotations[:, 1] = [pose.quat((1, 0, 0), angle) for angle in (0, 20, 40, 20, 0)]
    root = placing.roots(sk, m.layers, rotations, np.zeros(5), [(0, {HAND: BAR.target()})])[1]
    rotations[-1, 0] = pose.quat((0, 1, 0), last_turned)
    clip = {"name": "swing", "times": np.arange(5) / 30, "rotations": rotations, "root_translation": root, "loop": True}
    export_glb.write(tmp_path / f"{verify.NAME}.glb", m, [clip], INFO)
    line = {"kind": "line", "prop": "bar", "point": list(bar.at), "axis": [1.0, 0.0, 0.0]}
    meta = {
        "anchors": anchors.describe(sk, {"hand": HAND}),
        "setups": {"rack": {"props": [bar.describe(), *(prop.describe() for prop in more)]}},
        "clips": [{"name": "swing", "loop": True, "setup": "rack", "holds": [{"time": 0.0, "hold": {"hand": line}}]}],
        "poses": {
            "hang": {"rootTranslation": [0.0, 1.1, 0.0], "rotations": {}, "setup": "rack", "hold": {"hand": line}}
        },
    }
    monkeypatch.setattr(holds, "DIST", tmp_path)
    monkeypatch.setattr(holds, "_metadata", lambda: meta)
    return verify.check_anchors(m, *verify.written(m))


def test_the_check_reads_the_written_clips_and_holds_and_passes_a_figure_on_its_bar(tmp_path, monkeypatch):
    ok, detail = built(tmp_path, monkeypatch)
    assert ok and detail.startswith("6 of 6 poses and frames held; anchors at most 0.0 mm off")


def test_the_check_fails_a_bar_that_is_a_centimetre_off(tmp_path, monkeypatch):
    ok, detail = built(
        tmp_path, monkeypatch, Prop("bar", "cylinder", (0.0, 2.01, 0.0), axis="x", radius=0.05, length=1.0)
    )
    assert not ok and detail.startswith("pose hang: hand off bar by 10.0 mm (limit 5)")


def test_the_check_fails_a_body_that_passes_through_a_prop(tmp_path, monkeypatch):
    shelf = Prop("shelf", "box", (0.0, 1.1, 0.0), size=(0.3, 0.06, 0.3))
    ok, detail = built(tmp_path, monkeypatch, more=[shelf])
    assert not ok and detail.startswith("pose hang: into shelf by 30.0 mm (limit 8)")


def test_the_check_sees_a_single_vertex_in_a_prop(tmp_path, monkeypatch):
    corner = Prop("corner", "box", (0.06, 1.1, -0.06), size=(0.04, 0.04, 0.04))
    ok, detail = built(tmp_path, monkeypatch, more=[corner])
    assert not ok and detail.startswith("pose hang: into corner by 10.0 mm (limit 8)")


def test_the_check_fails_a_looping_clip_that_ends_turned_where_it_began(tmp_path, monkeypatch):
    ok, detail = built(tmp_path, monkeypatch, last_turned=20.0)
    assert not ok and "swing ends away from where it began by 24.6 mm (limit 1)" in detail


def test_a_patch_on_the_left_must_mirror_its_twin_on_the_right():
    V, F = box((-0.2, 0.0, -0.05), (-0.1, 0.3, 0.05))
    W, G = meshops.mirror_x(V, F)
    cell = np.repeat([334, 335], 8).astype(np.uint16)
    shade = np.ones(16, np.float32)
    joints, weights = np.zeros((16, 4), np.uint16), np.tile(np.float32([1, 0, 0, 0]), (16, 1))

    def figure(left):
        P = np.concatenate([V, left]).astype(np.float32)
        layer = model.Layer("body", P, P, model.uv_for(cell, shade), joints, weights,
                            np.concatenate([F, G + 8]).astype(np.uint32), cell, shade)  # fmt: skip
        return model.Model(chain_skeleton(), {"body": layer}, [])

    listed = [{"cell": 334, "covering": "external_oblique_r"}, {"cell": 335, "covering": "external_oblique_l"}]
    assert verify.check_symmetry(figure(W), listed) == (True, "max left/right difference 0.00e+00")
    ok, detail = verify.check_symmetry(figure(W + [0.0, 0.01, 0.0]), listed)
    assert not ok and detail == "max left/right difference 1.00e-02"


def test_verify_only_list_and_per_check_cache(monkeypatch, tmp_path):
    m = tiny_model()
    rel = SimpleNamespace(rigged=m, full=m, lite=m, clips=[], patches={})
    monkeypatch.setattr(verify, "BUILD", tmp_path / "build")
    monkeypatch.setattr(kept, "build_of", lambda body: tmp_path / "build")
    monkeypatch.setattr(verify, "DIST", tmp_path / "dist")
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / f"{verify.NAME}.json").write_text('{"patches": [], "setups": {}}\n', encoding="utf-8")

    calls = []

    def fake_closed(mod):
        calls.append(1)
        return True, "ok closed"

    monkeypatch.setattr(verify, "check_closed", fake_closed)

    listed = verify.run(release=rel, log=lambda *_: None, only="closed 2-manifold", list_checks=True)
    assert listed == [{"name": "closed 2-manifold, lite", "status": "stale"}]
    assert calls == []

    logs = []
    res1 = verify.run(release=rel, log=logs.append, only="closed 2-manifold")
    assert len(calls) == 1 and res1 == [{"name": "closed 2-manifold, lite", "ok": True, "detail": "ok closed"}]
    assert not (tmp_path / "build" / "verify" / "report.json").exists()

    listed2 = verify.run(release=rel, log=lambda *_: None, only="closed 2-manifold", list_checks=True)
    assert listed2 == [{"name": "closed 2-manifold, lite", "status": "cached"}]

    logs2 = []
    res2 = verify.run(release=rel, log=logs2.append, only="closed 2-manifold")
    assert len(calls) == 1 and res2 == res1
    assert any("[cached]" in line for line in logs2)

    with pytest.raises(SystemExit, match="no verification checks match"):
        verify.run(release=rel, log=lambda *_: None, only="nonexistent_check_xyz")


def test_a_listing_of_the_checks_reads_what_the_build_left_and_never_builds(monkeypatch, tmp_path):
    monkeypatch.setattr(verify, "BUILD", tmp_path / "build")
    monkeypatch.setattr(stages, "models_stand", lambda: False)
    monkeypatch.setattr(build, "models", lambda *_: pytest.fail("the listing built the models"))
    listed = verify.run(log=lambda *_: None, only="limits hold", list_checks=True)
    assert listed == [{"name": "limits hold", "status": "stale"}]


def test_what_a_tool_outside_python_left_counts_only_while_it_passed_on_these_files(monkeypatch, tmp_path):
    m = tiny_model()
    rel = SimpleNamespace(rigged=m, full=m, lite=m, clips=[], patches={})
    monkeypatch.setattr(verify, "BUILD", tmp_path)
    monkeypatch.setattr(kept, "build_of", lambda body: tmp_path)
    (tmp_path / "verify").mkdir()
    for file in ("", "-meshopt", "-face-meshopt", "-complete", "-complete-meshopt"):
        (tmp_path / "verify" / f"web-skin-check{file}.json").write_text('{"ok": true, "maxDeviation": 0.0}')
    stale = []
    monkeypatch.setattr(runtime, "stale", lambda: stale)

    def first(**options):
        return verify.run(release=rel, log=lambda *_: None, only="three.js skinning", **options)[0]

    assert first()["ok"] is True and first(list_checks=True)["status"] == "cached"
    stale.append("web-skin")
    assert first(list_checks=True)["status"] == "stale"
    assert first() == {"name": "three.js skinning", "ok": None, "detail": "not passed on these files: web-skin"}
    with pytest.raises(SystemExit, match="1 check"):
        first(rendered=lambda: None)


def test_the_checks_of_what_the_tools_outside_python_wrote_name_those_tools(monkeypatch):
    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    monkeypatch.delenv("PIPELINE_REALITYKIT", raising=False)
    asked = SimpleNamespace(lacking=tuple)
    checks = [c for c in verify.RUN if isinstance(c, verify.FileCheck) and c.reads == check_run.RUNTIME]
    named = {tool for check in checks for tool in check.given(asked)[0]}
    assert named == {name for name, *_ in [*runtime._web(), *runtime._realitykit()]}


def test_verify_include_runtime_and_needs_runtime():
    m = tiny_model()
    rel = SimpleNamespace(rigged=m, full=m, lite=m, clips=[], patches={})
    all_names = [c["name"] for c in verify.run(release=rel, log=lambda *_: None, list_checks=True)]
    no_rt = [c["name"] for c in verify.run(release=rel, log=lambda *_: None, list_checks=True, include_runtime=False)]
    assert tuple(n for n in all_names if n not in no_rt) == verify.RUNTIME_CHECKS
    assert verify.needs_runtime("balance") is False
    assert verify.needs_runtime("highlights") is True
    assert verify.needs_runtime("highlights", include_runtime=False) is False
