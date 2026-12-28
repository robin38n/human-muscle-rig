"""Motion files placed, baked and judged as `pipeline motion` does: hands and feet pinned, let go and taken again
(ADR 33, 37), a hop, hands that roll over a bar, and a body that lies or stands on its head (ADR 28, 34)."""

import numpy as np

from pipeline import anchors, masses, placing, ports, pose, props
from pipeline.anchors import PIN
from pipeline.checks import holds
from tests.baked import DATA, clip_of, degrees_between, failed, judged, motion_of, turned_by

X = np.eye(3)[0]


def test_the_pike_push_up_keeps_its_palms_on_their_pins(m, release):
    sk = m.skeleton
    motion = motion_of(m)
    q, root = clip_of(release, "pike_push_up")  # an example (ADR 27)
    first = pose.world_matrices(sk, q[0], root[0])  # pinned from the first frame (ADR 37)
    for side in ("_r", "_l"):
        palm, ball, hand = motion.anchors["flat_palm" + side], motion.anchors["ball" + side], sk.index("hand" + side)
        for f in range(len(q)):
            world = pose.world_matrices(sk, q[f], root[f])
            assert np.linalg.norm(palm.at(sk, m.layers, world) - palm.at(sk, m.layers, first)) < 1e-6, f
            assert turned_by(world[hand, :3, :3], first[hand, :3, :3]) < 1e-4, f
            # the legs do not reach: the root keeps the balls as near as the keys keep the distance between them
            assert np.linalg.norm(ball.at(sk, m.layers, world) - ball.at(sk, m.layers, first)) < 2e-3, f


def test_the_bottom_of_the_pike_push_up_as_a_pose_passes_every_check_of_pipeline_motion(models, tmp_path):
    # a fixture, not an example: a hand on a plane, not pinned
    _, results = judged(DATA / "pike_push_up.yaml", tmp_path)
    assert not failed(results), results


def test_a_foot_let_go_in_a_plank_steps_out_and_back_and_passes_every_check_of_pipeline_motion(m, tmp_path):
    solved, results = judged(DATA / "plank_step_out.yaml", tmp_path)  # a fixture, not an example (ADR 33)
    assert not failed(results), results
    sk = m.skeleton
    q, root = clip_of(solved, "plank_step_out")
    world = [pose.world_matrices(sk, a, b) for a, b in zip(q, root)]
    ball, *still = (
        np.array([solved.motion.anchors[name].at(sk, m.layers, w) for w in world])
        for name in ("ball_r", "flat_palm_r", "flat_palm_l", "ball_l")
    )
    assert ball[18, 1] > 0.15 and abs(ball[54, 1]) < 1e-3  # up behind at 0.6 s, on the floor again at 1.8 s
    assert np.linalg.norm(ball[54] - ball[0]) > 0.2 and np.linalg.norm(ball[-1] - ball[0]) < 1e-3  # a step out, back
    assert all(np.abs(s - s[0]).max() < 1e-3 for s in still)  # the palms and the left ball stay where they are
    steps = np.linalg.norm(np.diff(ball, axis=0), axis=1)
    assert steps[[0, 53, 54, 72, 125]].max() < 2e-3  # no jump where the foot is let go or taken


def test_a_clip_pinned_from_its_first_key_starts_where_its_poses_hold_puts_it_and_passes_every_check(m, tmp_path):
    path = DATA / "push_up_pinned.yaml"  # a fixture, not an example (ADR 37)
    solved, results = judged(path, tmp_path)
    assert not failed(results), results
    motion, (q, root) = motion_of(m, path), clip_of(solved, "push_up_pinned")
    _, holds = anchors.clip_holds(motion, "push_up_pinned")
    assert [h["time"] for h in holds] == [0.0, 0.0] and holds[0]["hold"] == anchors.pose_hold(motion, "plank")[1]
    assert {e["kind"] for e in holds[1]["hold"].values()} == {PIN}
    alone, at = placing.place_pose(m, motion, "plank")  # the first frame is the plank as it is shown by itself
    assert np.abs(root[0] - at).max() < 1e-5 and degrees_between(q[0], alone).max() < 1e-3
    assert "least 243" in results["balance"]["detail"]


def test_an_arm_let_go_reaches_in_that_frame_and_lets_its_bend_go_by_the_next_key(m, tmp_path):
    solved, results = judged(DATA / "pike_hand_lift.yaml", tmp_path)  # a fixture, not an example (ADR 37)
    assert not failed(results), results
    sk = m.skeleton
    motion, (q, root) = solved.motion, clip_of(solved, "pike_hand_lift")
    _, rotations, _ = motion.sample("pike_hand_lift")
    arm = [sk.index(j) for j in ("upper_arm_r", "forearm_r", "hand_r")]
    bent = degrees_between(q[:, arm], rotations[:, arm])  # each joint off the frame's own rotation
    turn = degrees_between(q[1:, arm], q[:-1, arm]) - degrees_between(rotations[1:, arm], rotations[:-1, arm])
    assert bent[24].max() > 1  # let go at 0.8 s (frame 24) with the upper arm bent 1.2 degrees
    assert turn[23:42].max() < 0.5  # which it dropped in that frame before
    assert bent[42].max() < 1e-6  # and let go of by the next key, at 1.4 s
    assert turn.max() < 1  # taken again at 2 s, a straight arm swings to the floor, as its elbow does not bend back
    setup, holds = anchors.clip_holds(motion, "pike_hand_lift")
    held = anchors.clip_frames(sk, q, root, holds, motion.anchors, motion.setups.get(setup, {}))
    palm = [(a, t) for a, t, _ in held[24].targets if a.name == "flat_palm_r"]  # judged by the hold before there
    world = pose.world_matrices(sk, q[24], root[24])
    assert palm and all(t.miss(a.at(sk, m.layers, world, t)) < 1e-4 for a, t in palm)


BENT_ELBOWS = """
poses:
  pike_bent_elbows:                 # the frame's own arms put the palms 48 mm closer together than their pins
    base: pike_folded
    forearm: {flexion: 20}
  pike_bent_elbows_hand_up:
    base: pike_folded_hand_up
    forearm_l: {flexion: 20}
    forearm_r: {flexion: 40}
clips:
  bent_hand_lift:
    keys:
      - [0.0, pike_wide]
      - [0.8, pike_bent_elbows, {let_go: [flat_palm_r]}]
      - [1.4, pike_bent_elbows_hand_up]
"""


def test_the_root_eases_out_the_shift_an_anchor_let_go_gave_it(m, tmp_path):
    own = tmp_path / "bent.yaml"
    own.write_text(BENT_ELBOWS)
    motion = motion_of(m, DATA / "pike_hand_lift.yaml", own)
    _, rotations, lift = motion.sample("bent_hand_lift")
    _, root = placing.place_clip(m, motion, "bent_hand_lift", rotations, lift)
    # with both palms the root's side lies between where each palm alone would put it; the left alone puts it 48 mm
    # over, which the root reaches by the next key instead of in the frame the right is let go
    step = np.linalg.norm(np.diff(root, axis=0), axis=1)
    assert abs(root[42, 0] - root[24, 0]) > 0.04 and step[23] < 0.002 and step.max() < 0.005


REACH_ENDS = """
clips:
  reach_ends:                       # the arms bent by their reach as the hips fold, until a key ends their reach
    keys:
      - [0.0, pike_wide]
      - [0.8, pike_folded]
      - [1.4, pike_folded, {reach: []}]
      - [2.0, pike_wide]
"""


def test_an_arm_whose_reach_a_key_ends_keeps_its_bend_in_that_frame_and_lets_it_go_by_the_next_key(m, tmp_path):
    sk = m.skeleton
    own = tmp_path / "ends.yaml"
    own.write_text(REACH_ENDS)
    motion = motion_of(m, DATA / "pike_hand_lift.yaml", own)
    _, rotations, lift = motion.sample("reach_ends")
    q, _ = placing.place_clip(m, motion, "reach_ends", rotations, lift)
    arm = [sk.index(j) for j in ("upper_arm_r", "forearm_r", "radius_r", "hand_r")]
    bent = degrees_between(q[:, arm], rotations[:, arm])  # each joint off the frame's own rotation
    turn = degrees_between(q[1:, arm], q[:-1, arm]) - degrees_between(rotations[1:, arm], rotations[:-1, arm])
    assert bent[42].max() > 1  # the reach ends at 1.4 s (frame 42) with the upper arm bent 1.2 degrees
    assert turn.max() < 0.5
    assert bent[60].max() < 1e-6  # and let go of by the next key, at 2.0 s


def test_a_hand_taken_again_by_an_arm_that_reaches_comes_down_on_its_target_and_a_pause_after_stays(m):
    sk = m.skeleton
    data = ports.cases(pose.Motion.of(m))
    keys = data["clips"]["let_go_reaching"]["keys"]  # the right palm let go at 0.2 s and taken again at 0.6 s
    last = keys[-1]
    keys += [{"time": last["time"] + 0.2, "pose": last["pose"]}, {"time": last["time"] + 1.2, "pose": last["pose"]}]
    motion = ports._motion(sk, data)
    _, rotations, lift = motion.sample("let_go_reaching")
    q, root = placing.place_clip(m, motion, "let_go_reaching", rotations, lift)
    taken, still = round(last["time"] * pose.FPS), round((last["time"] + 0.2) * pose.FPS)
    palm = motion.anchors["flat_palm_r"]
    heights = [palm.at(sk, m.layers, pose.world_matrices(sk, q[f], root[f]))[1] for f in range(taken, len(q))]
    assert np.abs(heights).max() < 1e-6  # on the floor from where it is taken again
    # the second held once the root has eased out the shift of the hand taken again
    assert np.linalg.norm(root[still:] - root[still], axis=1).max() < 1e-6


def test_a_hop_flies_on_a_throw_under_gravity_and_lands_where_it_left_passing_every_check(m, tmp_path):
    solved, results = judged(DATA / "hop.yaml", tmp_path)  # a fixture, not an example (ADR 37)
    assert not failed(results), results
    assert "8 in flight" in results["balance"]["detail"]
    sk = m.skeleton
    motion, (q, root) = solved.motion, clip_of(solved, "hop")
    _, holds = anchors.clip_holds(motion, "hop")
    assert [h["time"] for h in holds] == [0.0, 0.8, 1.1] and holds[1]["hold"] == {}
    up, down = 24, 33  # the last frame on the floor and the first again, at 0.8 and 1.1 s
    frames = anchors.clip_frames(sk, q, root, holds, motion.anchors, {})
    assert [frame.flying for frame in frames] == [up < f < down for f in range(len(q))]
    assert [frame.hold for frame in frames[up : down + 1 : down - up]] == [{}, holds[2]["hold"]]  # it lands on its hold
    mass = masses.Mass(sk)
    centre = np.array([mass.centre(pose.world_matrices(sk, a, b)) for a, b in zip(q, root)])
    pulled = np.diff(centre[up : down + 1], 2, axis=0) * pose.FPS**2
    assert np.abs(pulled - masses.GRAVITY).max() < 1e-6  # in the air gravity alone moves the centre of mass
    assert np.abs(root[down] - root[up]).max() < 1e-4  # it comes down where it left
    assert 0.105 < centre[up:down, 1].max() - centre[up, 1] < 0.115  # g (0.3 s)^2 / 8 = 110 mm up


LOW_LANDING = """
clips:
  low_landing:                      # a hop off the straight legs that lands with the knees bent halfway
    keys:
      - [0.0, hop_stand]
      - [0.4, hop_low]
      - [0.6, hop_stand, {let_go: [heel, ball]}]
      - [0.9, hop_low]
      - [1.3, hop_stand]
"""


def test_a_hop_comes_down_with_its_centre_of_mass_where_it_left_whatever_pose_it_lands_in(m, tmp_path):
    sk = m.skeleton
    own = tmp_path / "low.yaml"
    own.write_text(LOW_LANDING)
    motion = motion_of(m, DATA / "hop.yaml", own)
    _, rotations, lift = motion.sample("low_landing")
    q, root = placing.place_clip(m, motion, "low_landing", rotations, lift)
    up, down = 18, 27  # the last frame on the floor and the first again, at 0.6 and 0.9 s
    mass = masses.Mass(sk)
    centre = [mass.centre(pose.world_matrices(sk, q[f], root[f])) for f in (up, down)]
    assert np.linalg.norm((centre[1] - centre[0])[[0, 2]]) < 1e-4
    heel = motion.anchors["heel_r"]
    feet = [heel.at(sk, m.layers, pose.world_matrices(sk, q[f], root[f])) for f in (up, down)]
    assert np.linalg.norm((feet[1] - feet[0])[[0, 2]]) < 0.02


def test_the_muscle_up_passes_every_check_of_pipeline_motion_its_hands_rolling_over_the_bar_in_the_false_grip(
    m, tmp_path
):
    solved, results = judged(DATA / "muscle_up.yaml", tmp_path)  # a fixture, not an example (ADR 30)
    assert not failed(results), results
    sk = m.skeleton
    q, root = clip_of(solved, "muscle_up")
    for side in ("_r", "_l"):
        grip, hand = solved.motion.anchors["false_grip" + side], sk.index("hand" + side)
        first = pose.world_matrices(sk, q[0], root[0])
        along = first[hand, :3, :3].T @ X  # the bar's axis in the hand at the hang
        rolled = 0.0
        for f in range(len(q)):
            world = pose.world_matrices(sk, q[f], root[f])
            assert np.linalg.norm(grip.at(sk, m.layers, world) - grip.at(sk, m.layers, first)) < 1e-6, f
            assert np.allclose(world[hand, :3, :3] @ along, X, atol=1e-5), f
            rolled = max(rolled, turned_by(world[hand, :3, :3], first[hand, :3, :3]))
        assert rolled > 90  # degrees: from the hang to the support the hand rolls over the bar


def test_a_body_held_by_its_whole_surface_rolls_to_rest_on_its_front_and_side_and_its_clip_passes_every_check(
    m, tmp_path
):
    solved, results = judged(DATA / "lying.yaml", tmp_path)  # a fixture, not an example (ADR 34)
    assert not failed(results), results
    sk = m.skeleton
    mass, body = masses.Mass(sk), solved.motion.anchors["body"]
    for name in ("front_rest", "side_rest"):
        q, root = solved.placed[name]
        world = pose.world_matrices(sk, q, root)
        P = body.surface(sk, m.layers, world)
        assert abs(P[:, 1].min()) < 1e-8, name  # on the floor and not in it
        touching = P[P[:, 1] < placing.REST_TOUCH][:, [0, 2]]
        assert len(touching) >= 3 and placing._tip(placing._hull(touching), mass.centre(world)[[0, 2]]) is None, name
        assert np.allclose(root[[0, 2]], 0.0), name  # the root stays above where it was set down
    # every frame rests from its own tilt: the clip's first frame is the pose alone, and the loop closes
    q, root = clip_of(solved, "side_leg_lift")
    alone, root_alone = solved.placed["side_rest"]
    assert np.allclose(root[0], root_alone, atol=1e-9) and np.allclose(q[0], alone, atol=1e-9)
    assert np.allclose(root[-1], root[0], atol=1e-9) and np.allclose(q[-1], q[0], atol=1e-9)


def test_a_body_in_any_tilt_rolls_to_rest_on_a_few_of_its_vertices_as_on_all_of_them(m):
    sk, body, floor = m.skeleton, motion_of(m).anchors["body"], props.floor()
    rng, mass, held = np.random.default_rng(5), masses.segments(sk), body._held(sk, m.layers)
    for _ in range(12):
        q = np.tile(pose.IDENTITY, (len(sk.names), 1))
        q[0], q[1:, 0] = rng.normal(size=4), rng.uniform(-0.1, 0.1, len(q) - 1)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        world = pose.world_matrices(sk, q)
        P = held.skinned(np.arange(len(held.V)), pose.skin_matrices(sk, world))
        R, T = placing._rolled(P, mass.centre(world), 0.0)[0][-1]
        turn, root = placing.rest(sk, m.layers, q, body, floor)
        assert (
            np.allclose(pose.qmat(turn), R, atol=1e-9)
            and abs((R @ sk.offsets[0] + T)[1] - sk.offsets[0][1] - root[1]) < 1e-9
        )


def test_a_headstand_on_the_crown_and_a_tripod_with_the_knees_on_the_upper_arms_pass_every_check_of_pipeline_motion(
    models, tmp_path
):
    m, light = models
    solved, results = judged(DATA / "headstand.yaml", tmp_path)  # a fixture, not an example (ADR 28)
    assert not failed(results), results
    sk, motion = m.skeleton, solved.motion
    crown, floor = motion.anchors["crown"], props.floor()
    for name in ("headstand", "tripod"):
        world = pose.world_matrices(sk, *solved.placed[name])
        assert abs(crown.at(sk, m.layers, world, floor)[1]) < 1e-6, name  # the head rests on the floor ...
        assert world[sk.index("pelvis"), 1, 3] > 0.7 > world[sk.index("head"), 1, 3], name  # ... upside down
        assert anchors.touches(anchors.pose_hold(motion, name)[1], motion.anchors) == (
            [(motion.anchors[f"knee{s}"], motion.anchors[f"upper_arm_back{s}"]) for s in ("_r", "_l")]
            if name == "tripod"
            else []
        )
    # the knees lie on the backs of the arms in both models: the point within 5 mm of the arm's surface
    world = pose.world_matrices(sk, *solved.placed["tripod"])
    touches = anchors.touches(anchors.pose_hold(motion, "tripod")[1], motion.anchors)
    for layers in (m.layers, light.layers):
        worst, away = holds.against_body(m, layers, world, touches)
        assert worst["miss"][0] < holds.HOLD_LIMITS["miss"] and not away, worst
