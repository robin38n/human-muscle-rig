import numpy as np
import pytest
from scipy.spatial import cKDTree

from pipeline import meshops, placing, pose, rig, skin
from tests.shapes import armed_skeleton, box, chain_skeleton, tiny_model


def test_quaternion_product_matches_matrix_product():
    a, b = pose.quat((1, 0, 0), 30), pose.quat((0, 0, 1), 50)
    assert np.allclose(pose.qmat(pose.qmul(a, b)), pose.qmat(a) @ pose.qmat(b))


def test_slerp_hits_both_ends_and_the_middle():
    a, b = pose.quat((1, 0, 0), 0), pose.quat((1, 0, 0), 90)
    assert np.allclose(pose.slerp(a, b, 0.0), a) and np.allclose(pose.slerp(a, b, 1.0), b)
    assert np.allclose(pose.slerp(a, b, 0.5), pose.quat((1, 0, 0), 45))


def test_flexion_moves_a_point_above_the_joint_forward():
    sk = chain_skeleton()
    q = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    q[1] = pose.quat(sk.axes["j1"]["flexion"], 90)
    matrices = pose.skin_matrices(sk, pose.world_matrices(sk, q))
    point = np.array([[0.0, 0.5, 0.0]])  # 0.2 above joint 1
    moved = pose.skin(point, np.array([[1, 0, 0, 0]]), np.array([[1.0, 0, 0, 0]]), matrices)
    assert np.allclose(moved, [[0.0, 0.3, 0.2]])
    # a point bound to the parent stays where it is
    still = pose.skin(point, np.array([[0, 0, 0, 0]]), np.array([[1.0, 0, 0, 0]]), matrices)
    assert np.allclose(still, point)


def test_rest_pose_leaves_everything_in_place():
    sk = chain_skeleton()
    q = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    matrices = pose.skin_matrices(sk, pose.world_matrices(sk, q))
    assert np.allclose(matrices, np.eye(4))


def test_many_points_are_skinned_as_few(monkeypatch):
    rng = np.random.default_rng(2)
    V, joints, weights = rng.normal(size=(50, 3)), rng.integers(0, 3, (50, 4)), rng.dirichlet(np.ones(4), 50)
    matrices = rng.normal(size=(3, 4, 4))
    expected = pose.skin(V, joints, weights, matrices)
    monkeypatch.setattr(pose, "SKINNED", 7)
    assert np.allclose(pose.skin(V, joints, weights, matrices), expected, rtol=1e-14, atol=1e-14)


def test_a_limb_moved_in_a_posed_body_lies_where_posing_the_whole_body_puts_it():
    sk, root = armed_skeleton(), (0.1, 0.2, 0.3)
    q, other = np.random.default_rng(0).normal(size=(2, len(sk.names), 4))
    q, other = (a / np.linalg.norm(a, axis=1, keepdims=True) for a in (q, other))
    arm = sk.index("arm_r")
    other = np.where(np.isin(np.arange(len(q)), sk.below(arm))[:, None], other, q)
    moved = pose.moved(sk, pose.world_matrices(sk, q, root), other, arm)
    assert np.array_equal(moved, pose.world_matrices(sk, other, root))


def test_influences_are_capped_normalised_and_padded_with_joint_zero():
    rng = np.random.default_rng(1)
    W = rng.random((200, 7))
    W[W < 0.3] = 0
    W[:, 0] += 1e-3
    W /= W.sum(1, keepdims=True)
    joints, weights = skin.top_influences(W, [-1, 0, 1, 2, 3, 4, 5])
    assert joints.shape == weights.shape == (200, 4)
    assert np.allclose(weights.sum(1), 1.0, atol=1e-6)
    assert (joints[weights == 0] == 0).all()


def test_dropped_weight_goes_to_neighbouring_joints():
    # six joints in a chain, the weakest in the middle: its weight must go to its neighbours,
    # not be smeared over the far ends as plain renormalisation would do
    W = np.array([[0.25, 0.25, 0.05, 0.05, 0.2, 0.2]])
    joints, weights = skin.top_influences(W, [-1, 0, 1, 2, 3, 4])
    dense = np.zeros(6)
    dense[joints[0]] = weights[0]
    assert dense[2] == 0 and dense[3] == 0
    assert np.isclose(dense[0], 0.25) and np.isclose(dense[5], 0.2)
    assert dense[1] > 0.25 and dense[4] > 0.2
    position = np.arange(6)
    assert abs(dense @ position - W[0] @ position) < 0.1  # mean position along the chain barely moves


def test_every_weight_dropped_goes_where_a_walk_joint_by_joint_puts_it():
    parents = [-1, 0, 1, 2, 1, 4, 5, 1, 7]  # a trunk with three limbs
    hops = np.zeros((9, 9))
    for a in range(9):
        for b in range(9):
            up = [[j] for j in (a, b)]
            for way in up:
                while parents[way[-1]] >= 0:
                    way.append(parents[way[-1]])
            hops[a, b] = min(up[0].index(j) + up[1].index(j) for j in set(up[0]) & set(up[1]))
    rng = np.random.default_rng(3)
    W = rng.dirichlet(np.full(9, 0.6), 300)
    joints, weights = skin.top_influences(W, parents)
    for own, j, found in zip(W, joints, weights):
        w = np.where(own < 1e-4, 0, own)
        while (w > 0).sum() > 4:
            drop = min(np.flatnonzero(w), key=lambda j: w[j])
            share, w[drop] = w[drop], 0.0
            near = sorted(np.flatnonzero(w), key=lambda k: (hops[drop, k], k))[:2]
            near = [k for k in near if hops[drop, k] <= hops[drop, near[0]] + 1]
            inverse = np.array([1 / hops[drop, k] for k in near])
            w[near] += share * inverse / inverse.sum()
        dense = np.zeros(9)
        np.add.at(dense, j, found)
        assert np.allclose(dense, w / w.sum(), atol=1e-6)


def test_a_weight_field_read_from_its_file_is_the_one_written(tmp_path):
    rng = np.random.default_rng(0)
    values = rng.uniform(size=(4, 5, 6, 7)).astype(np.float32)
    values[rng.uniform(size=(4, 5, 6)) < 0.6] = 0  # cells and joints without any weight
    values[..., [2, 5]] = 0
    limb, one = rng.integers(-1, 3, (4, 5, 6)), rng.uniform(size=(4, 5, 6)) < 0.5
    bone, owner = rng.uniform(size=(4, 5, 6)) < 0.1, rng.integers(0, 9, (4, 5, 6)).astype(np.uint16)
    made = skin.Field(values, np.array([-0.2, 0.1, 0.3]), 0.00375, limb, np.arange(9), one, bone, owner)
    made.save(tmp_path / "field.npz")
    read = skin.Field.load(tmp_path / "field.npz")
    for name in ("values", "origin", "limb", "structure_limb", "one_piece", "bone", "owner"):
        a, b = getattr(made, name), getattr(read, name)
        assert a.dtype == b.dtype and np.array_equal(a, b), name
    assert read.spacing == made.spacing


def test_the_cells_of_the_weight_field_take_the_mean_of_their_bones():
    rng = np.random.default_rng(1)
    part = rng.integers(0, 4, (6, 9, 12)) * (rng.uniform(size=(6, 9, 12)) < 0.4)
    table = np.vstack([np.zeros(5), rng.dirichlet(np.ones(5), 3)]).astype(np.float32)
    fraction = skin.block_mean((part > 0).astype(np.float32))
    found = skin._of_bones(part, table, fraction)
    expected = np.stack([skin.block_mean(table[part, j]) for j in range(5)], axis=-1)
    assert np.allclose(found, expected / np.maximum(fraction, 1e-6)[..., None], atol=1e-6)


def test_unknown_rotation_in_a_pose_is_an_error(tmp_path):
    sk = chain_skeleton()
    path = tmp_path / "motion.yaml"
    path.write_text("poses:\n  bad:\n    j1: {twirl: 10}\nclips: {}\n")
    with pytest.raises(ValueError, match="no rotation 'twirl'"):
        pose.Motion(sk, path).local("bad")


def test_clip_sampling_starts_and_ends_on_its_key_poses(tmp_path):
    sk = chain_skeleton()
    path = tmp_path / "motion.yaml"
    path.write_text(
        "poses:\n  rest: {}\n  bent:\n    j1: {flexion: 40}\n"
        "clips:\n  nod:\n    keys:\n      - [0.0, rest]\n      - [1.0, bent]\n"
    )
    times, frames, lift = pose.Motion(sk, path).sample("nod")
    assert len(times) == 31 and not lift.any()
    assert np.allclose(frames[0, 1], [0, 0, 0, 1]) and np.allclose(frames[-1, 1], pose.quat((1, 0, 0), 40))
    assert np.allclose(frames[15, 1], pose.quat((1, 0, 0), 20))  # eased motion is symmetric around its middle


def test_a_passed_key_is_reached_at_its_time_without_stopping_on_a_smooth_curve(tmp_path):
    sk = chain_skeleton()
    path = tmp_path / "motion.yaml"
    path.write_text(
        "poses:\n  rest: {}\n  bent:\n    j1: {flexion: 40}\n  far:\n    j1: {flexion: 30}\n"
        "clips:\n  nod:\n    keys:\n      - [0.0, rest]\n      - [1.0, far, {pass: true}]\n      - [2.0, bent]\n"
        "  stops:\n    keys:\n      - [0.0, rest]\n      - [1.0, far]\n      - [2.0, bent]\n"
        "  bad:\n    keys:\n      - [0.0, rest, {pass: true}]\n      - [1.0, bent]\n"
    )
    motion = pose.Motion(sk, path)

    def angle(frames):  # of j1, which turns about x
        return 2 * np.degrees(np.arctan2(frames[:, 1, 0], frames[:, 1, 3]))

    passed, stopped = angle(motion.sample("nod")[1]), angle(motion.sample("stops")[1])
    assert np.isclose(passed[30], 30) and np.isclose(passed[0], 0) and np.isclose(passed[-1], 40)
    assert abs(stopped[31] - stopped[30]) < 0.1  # an ordinary key stops the motion
    step = np.diff(passed)
    assert step[30] > 0.5 and abs(step[30] - step[29]) < 0.3 * step[29]  # through the passed key at speed
    assert np.abs(np.diff(step)).max() < 0.25  # no corner anywhere
    with pytest.raises(ValueError, match="cannot pass"):
        motion.sample("bad")


def test_a_folder_of_motion_files_is_read_as_one_and_a_name_may_be_used_once(tmp_path):
    sk = chain_skeleton()
    (tmp_path / "poses.yaml").write_text("poses:\n  rest: {}\n  bent:\n    j1: {flexion: 40}\n")
    (tmp_path / "clips.yaml").write_text("clips:\n  nod:\n    keys:\n      - [0.0, rest]\n      - [1.0, bent]\n")
    both = pose.Motion(sk, tmp_path)
    assert list(both.poses) == ["rest", "bent"] and list(both.clips) == ["nod"]
    assert np.allclose(both.sample("nod")[1][-1, 1], pose.quat((1, 0, 0), 40))
    (tmp_path / "more.yaml").write_text("poses:\n  bent: {}\n")
    with pytest.raises(ValueError, match="already has 'bent'"):
        pose.Motion(sk, tmp_path)


def test_a_pose_starts_from_its_base_and_is_public_or_a_step_only_if_it_says_so(tmp_path):
    sk = chain_skeleton()
    path = tmp_path / "motion.yaml"
    path.write_text(
        "poses:\n"
        "  deeper: {base: bent, j1: {flexion: 60}}\n"  # a base may come later in the file
        "  bent: {public: true, step: true, lift: 0.2, j1: {flexion: 40}, j2: {flexion: 10}}\n"
        "clips: {}\n"
    )
    m = pose.Motion(sk, path)
    q, lift = m.local("deeper")
    assert np.allclose(q[1], pose.quat((1, 0, 0), 60)) and np.allclose(q[2], pose.quat((1, 0, 0), 10))
    assert lift == 0.2
    assert m.public == ["bent"] and [name for name, spec in m.poses.items() if spec.get("step")] == ["bent"]
    path.write_text("poses:\n  a: {base: b}\n  b: {base: a}\nclips: {}\n")
    with pytest.raises(ValueError, match="leads back to itself"):
        pose.Motion(sk, path)
    path.write_text("poses:\n  a: {base: nothing}\nclips: {}\n")
    with pytest.raises(ValueError, match="does not exist"):
        pose.Motion(sk, path)


def motion(tmp_path, sk, poses):
    path = tmp_path / "motion.yaml"
    path.write_text(f"poses: {poses}\nclips: {{}}\n")
    return pose.Motion(sk, path)


def arm_direction(sk, q, side):
    """World direction of the upper arm (shoulder to elbow) for local rotations q."""
    world = pose.world_matrices(sk, q)
    return world[sk.index("forearm" + side), :3, 3] - world[sk.index("arm" + side), :3, 3]


def test_a_paired_joint_name_poses_both_sides_as_mirror_images(tmp_path):
    sk = armed_skeleton()
    q, _ = motion(tmp_path, sk, "{t: {arm: {abduction: 90}}}").local("t")
    right, left = arm_direction(sk, q, "_r"), arm_direction(sk, q, "_l")
    assert np.allclose(right, [-0.3, 0, 0], atol=1e-9)  # the right arm points to the body's right
    assert np.allclose(left, right * [-1, 1, 1], atol=1e-9)


def test_a_turn_about_the_bone_listed_after_a_bend_turns_about_the_bent_bone_and_reads_back(tmp_path):
    sk = chain_skeleton()
    sk.axes["j1"]["rotation"] = np.array([0.0, 1.0, 0.0])  # the bone from j1 to j2, in the rest pose
    q, _ = motion(tmp_path, sk, "{p: {j1: {flexion: 90, rotation: 30}}}").local("p")
    world = pose.world_matrices(sk, q)
    bone = world[2, :3, 3] - world[1, :3, 3]
    assert np.allclose(world[1, :3, :3] @ [0.0, 1.0, 0.0], bone / np.linalg.norm(bone))  # the axis went with the bend
    assert np.allclose(bone, pose.qrotate(pose.quat((1, 0, 0), 90), [0.0, 0.3, 0.0]), atol=1e-12)  # no joint moved
    found = pose.decompose(sk.axes["j1"], q[1])
    assert np.isclose(found["flexion"], 90) and np.isclose(found["rotation"], 30)


def test_rotations_compose_in_listed_order_first_outermost(tmp_path):
    sk = armed_skeleton()
    q, _ = motion(tmp_path, sk, "{p: {arm_r: {flexion: 90, abduction: 90}}}").local("p")
    # abducted first (arm to the side), then flexed about the left-right axis, which leaves it there
    assert np.allclose(arm_direction(sk, q, "_r"), [-0.3, 0, 0], atol=1e-9)


def test_shoulder_rhythm_turns_the_girdle_and_keeps_the_arm_where_it_was_put(tmp_path):
    rule = {"shoulder_rhythm": {"arm": "arm", "from": 30, "share": 0.5, "limit": 40, "split": {"girdle.upward": 1.0}}}
    plain = motion(tmp_path, armed_skeleton(), "{up: {arm_r: {abduction: 150}}}").local("up")[0]
    sk = armed_skeleton(rule)
    q, _ = motion(tmp_path, sk, "{up: {arm_r: {abduction: 150}}}").local("up")
    girdle = q[sk.index("girdle_r")]
    assert np.allclose(girdle, pose.quat(sk.axes["girdle_r"]["upward"], 40))  # (150 - 30) / 2, capped at 40
    assert np.allclose(q[sk.index("girdle_l")], [0, 0, 0, 1])  # the other arm hangs
    # relative to the trunk the arm has the rotation it was given, so its direction is unchanged
    carried = pose.qmul(girdle, q[sk.index("arm_r")])
    assert np.allclose(pose.qmat(carried), pose.qmat(plain[sk.index("arm_r")]), atol=1e-9)


def test_shoulder_rhythm_turns_the_girdle_down_for_an_arm_behind_the_trunk(tmp_path):
    rule = {"shoulder_rhythm": {"arm": "arm", "from": 30, "share": 0.5, "limit": 40, "split": {"girdle.upward": 1.0}}}
    sk = armed_skeleton(rule)
    poses = "{forward: {arm: {flexion: 70}}, back: {arm: {flexion: -70}}, side: {arm: {abduction: 70}}}"
    m = motion(tmp_path, sk, poses)
    upward = sk.axes["girdle_r"]["upward"]
    assert np.allclose(m.local("forward")[0][sk.index("girdle_r")], pose.quat(upward, 20))  # (70 - 30) / 2
    assert np.allclose(m.local("side")[0][sk.index("girdle_r")], pose.quat(upward, 20))
    back, _ = m.local("back")
    assert np.allclose(back[sk.index("girdle_r")], pose.quat(upward, -20))  # as far down as forward turns it up
    assert np.allclose(back[sk.index("girdle_l")], pose.quat(sk.axes["girdle_l"]["upward"], -20))
    assert np.allclose(arm_direction(sk, back, "_r") / 0.3, [0, -np.cos(np.radians(70)), -np.sin(np.radians(70))])


def swinging(sk):
    """The arms of armed_skeleton with `horizontal` outermost, as on the upper arm of rig/joints.yaml."""
    for side, y in (("_r", 1.0), ("_l", -1.0)):
        sk.axes["arm" + side] = {"horizontal": np.array([0.0, y, 0.0]), **sk.axes["arm" + side]}
    return sk


def test_horizontal_swings_a_raised_arm_about_the_vertical_behind_the_body_and_across_it(tmp_path):
    sk = swinging(armed_skeleton())
    poses = "{back: {arm: {abduction: 90, horizontal: -40}}, across: {arm: {flexion: 90, horizontal: 30}}}"
    m = motion(tmp_path, sk, poses)
    c, s = np.cos(np.radians(40)), np.sin(np.radians(40))
    back, _ = m.local("back")
    assert np.allclose(arm_direction(sk, back, "_r") / 0.3, [-c, 0, -s])  # out to the side, then swung back
    assert np.allclose(arm_direction(sk, back, "_l") / 0.3, [c, 0, -s])
    across, _ = m.local("across")
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    assert np.allclose(arm_direction(sk, across, "_r") / 0.3, [s, 0, c])  # forward, then past the middle


def test_shoulder_rhythm_keeps_the_blade_up_for_a_raised_arm_swung_back_or_across(tmp_path):
    rule = {"shoulder_rhythm": {"arm": "arm", "from": 30, "share": 0.5, "limit": 40, "split": {"girdle.upward": 1.0}}}
    sk = swinging(armed_skeleton(rule))
    poses = "{back: {arm: {abduction: 90, horizontal: -45}}, across: {arm: {flexion: 90, horizontal: 45}}}"
    m = motion(tmp_path, sk, poses)
    upward = sk.axes["girdle_r"]["upward"]
    # 90 up and 45 behind: (90 - 30) / 2 less twice (45 - 30) / 2, still up
    assert np.allclose(m.local("back")[0][sk.index("girdle_r")], pose.quat(upward, 15))
    assert np.allclose(m.local("across")[0][sk.index("girdle_r")], pose.quat(upward, 30))  # as for any arm at 90


def test_floor_offset_rests_the_lowest_point_at_the_given_height():
    m = tiny_model()  # a column from y = 0 to 0.9
    q = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    q[0] = pose.quat((0, 0, 1), 180)  # upside down about the origin: now it spans -0.9 to 0
    assert np.allclose(placing.floor_offset(m.skeleton, m.layers, q, step=1), [0, 0.9, 0])
    assert np.allclose(placing.floor_offset(m.skeleton, m.layers, q, lift=0.2, step=1), [0, 1.1, 0])


def test_weights_of_a_left_point_are_those_of_its_mirror_image_with_twins_swapped():
    # two cells along x; joint 1 (right) owns the outer cell, the midline joint 0 the inner one
    values = np.zeros((2, 2, 2, 3), np.float32)
    values[0] = [0.2, 0.7, 0.1]
    values[1] = [0.6, 0.3, 0.1]
    mirror = np.array([0, 2, 1])
    weights = skin.Field(values, np.array([-2.0, 0.0, 0.0]), 1.0, np.zeros((2, 2, 2), int), np.zeros(1, int))
    right = weights.sample([[-1.5, 0.5, 0.5]], mirror)
    left = weights.sample([[1.5, 0.5, 0.5]], mirror)
    assert np.allclose(right, [[0.2, 0.7, 0.1]]) and np.allclose(left, [[0.2, 0.1, 0.7]])
    middle = weights.sample([[0.0, 0.5, 0.5]], mirror)
    assert np.isclose(middle[0, 1], middle[0, 2])  # on the midline both twins pull equally


def test_a_point_reads_only_cells_of_its_own_limb():
    # two cells side by side that belong to different limbs: no blending across the contact
    values = np.zeros((2, 2, 2, 2), np.float32)
    values[0, ..., 0] = 1  # arm side
    values[1, ..., 1] = 1  # trunk side
    limb = np.zeros((2, 2, 2), int)
    limb[0] = 1
    weights = skin.Field(values, np.array([-2.0, 0.0, 0.0]), 1.0, limb, np.zeros(1, int))
    on_the_contact = [[-1.0, 0.5, 0.5]]
    assert np.allclose(weights.sample(on_the_contact, np.arange(2), limb=1), [[1, 0]])
    assert np.allclose(weights.sample(on_the_contact, np.arange(2), limb=0), [[0, 1]])


def test_limbs_take_everything_hanging_on_their_first_joint():
    sk = armed_skeleton()
    sk.config["limbs"] = ["arm"]
    assert skin._limbs(sk).tolist() == [0, 0, 1, 1, 0, 1, 1]  # trunk, girdles: trunk; arms and forearms: limb 1


def eased_skeleton(steps):
    """trunk -> limb -> tip, with in-between joints on the limb."""
    from pipeline import rig

    names, parents = ["trunk", "limb"], [-1, 0]
    helpers = list(range(2, 2 + steps))
    names += [f"limb_ease{k + 1}" for k in range(steps)] + ["tip"]
    parents += [0] * steps + [1]
    positions = np.array([[0.0, 0.0, 0.0]] + [[0.0, 1.0, 0.0]] * (steps + 1) + [[0.0, 2.0, 0.0]])
    axes = {n: ({"flexion": np.array([1.0, 0.0, 0.0])} if n == "limb" else {}) for n in names}
    return rig.Skeleton(names, parents, positions, axes, {}, np.arange(len(names)), {}, {1: helpers})


def test_ease_hands_tissue_from_the_parent_through_the_in_between_joint_to_the_joint():
    sk = eased_skeleton(1)  # trunk, limb, limb_ease1, tip
    limb_share = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    W = np.stack([1 - limb_share, limb_share * 0.6, np.zeros(5), limb_share * 0.4], axis=1)  # limb and tip together
    eased = skin.ease(W, sk)
    assert np.allclose(eased[:, 0], [1, 0.5, 0, 0, 0])  # parent side
    assert np.allclose(eased[:, 2], [0, 0.5, 1, 0.5, 0])  # in-between joint
    assert np.allclose(eased[:, 1] + eased[:, 3], [0, 0, 0, 0.5, 1])  # the joint and what hangs on it
    assert np.allclose(eased[4, [1, 3]], [0.6, 0.4])  # their proportions are kept
    assert np.allclose(skin.ease(W, sk, joints=[1]), eased)
    assert np.allclose(skin.ease(W, sk, joints=[]), W)  # only the joints named are handed over


def test_twist_divides_the_weights_by_position_along_the_bone():
    sk = eased_skeleton(1)  # trunk, limb at y = 1, limb_ease1, tip at y = 2
    sk.twists = {1: (0.2, 0.8)}
    points = np.array([[0.3, y, 0.0] for y in (0.5, 1.2, 1.5, 1.8, 2.5, 1.8)])  # beside the bone: only y counts
    # what the nearer bone gave: all on the joint, all on the parent, mixtures, and again all on the parent
    W = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0.2, 0.8, 0, 0], [0.5, 0.3, 0, 0.2], [0, 0.6, 0, 0.4], [1, 0, 0, 0]])
    twisted = skin.twist(W, points, sk)
    assert np.allclose(twisted.sum(axis=1), 1)
    assert np.allclose(twisted[:, 0], [1, 1, 0.5, 0, 0, 0])  # parent: all before `from`, none beyond `to`
    assert np.allclose(twisted[:, 2], 0)  # in-between joints get their share from `ease` afterwards
    assert np.allclose(twisted[3:5, [1, 3]], [0.6, 0.4])  # joint and what hangs on it keep their proportions
    assert np.allclose(twisted[5], [0, 1, 0, 0])  # nothing hung on the joint there: the joint takes it
    elsewhere = np.zeros((1, 4))  # no weight on parent or joint (another limb): nothing to divide
    assert np.allclose(skin.twist(elsewhere, points[2:3], sk), 0)


def test_along_hands_a_structure_from_the_parent_to_the_joint_by_its_place_along_the_bone():
    sk = eased_skeleton(1)  # trunk, limb at y = 1, limb_ease1, tip at y = 2: the limb's bone points up
    y = np.array([0.5, 0.7, 1.1, 1.5])
    points = np.stack([np.full(4, 0.3), y, np.zeros(4)], axis=1)  # beside the joint, across it
    W = skin.along(points, sk, 1, 0.2, 0.6)
    assert np.allclose(W[:, 1], [0, 0, 0.3, 0.6])  # the parent alone up to 0.2 of the way, then evenly to 0.6
    assert np.allclose(W[:, 0], 1 - W[:, 1]) and not W[:, 2:].any()  # in-between joints come from `ease`
    assert np.allclose(skin.along(points[::-1], sk, 1, 0.2, 0.6), W[::-1])  # t follows the bone, not the order


def test_outward_hands_a_structure_to_the_joint_by_its_distance_from_it():
    sk = eased_skeleton(1)  # trunk, limb at y = 1, limb_ease1, tip at y = 2
    r = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    points = np.stack([r, np.ones(5), np.zeros(5)], axis=1)  # beside the joint: t = 0, 0.25, 0.5, 0.75, 1
    # what the field gave: shared out, all on the joint's side, all on the parent, mixed, and the parent alone
    W = np.array([[0.5, 0.3, 0, 0.2], [0, 0.6, 0, 0.4], [1, 0, 0, 0], [0.2, 0.8, 0, 0], [1, 0, 0, 0]])
    handed = skin.outward(W, points, sk, 1, 0.0, 0.5)
    assert np.allclose(handed.sum(axis=1), 1)
    assert np.allclose(handed[:, [1, 3]].sum(axis=1), [0, 0.5, 1, 1, 1])  # none at the nearest point, all from 0.5
    assert np.allclose(handed[1], [0.5, 0.3, 0, 0.2])  # the joint's side keeps its proportions, the trunk the rest
    assert np.allclose(handed[2], [0, 1, 0, 0])  # nothing hung on the joint there: the joint takes it
    assert np.allclose(skin.outward(W[::-1], points[::-1], sk, 1, 0.0, 0.5), handed[::-1])  # by distance, not order
    half = skin.outward(W, points, sk, 1, 0.0, 0.5, blend=0.5)  # half way from the field's share to that
    assert np.allclose(half[:, [1, 3]].sum(axis=1), (W[:, [1, 3]].sum(axis=1) + [0, 0.5, 1, 1, 1]) / 2)
    inward = skin.outward(W, points, sk, 1, 1.0, 0.5)  # a structure from far out on the parent in to the joint
    assert np.allclose(inward[:, [1, 3]].sum(axis=1), [1, 1, 1, 0.5, 0])


def test_cut_hands_a_structure_to_the_joint_by_its_place_along_the_joints_bone():
    sk = eased_skeleton(1)  # trunk, limb at y = 1, limb_ease1, tip at y = 2: the limb's bone points up
    points = np.array([[0.3, y, 0.0] for y in (0.9, 1.0, 1.05, 1.1, 1.3)])  # beside the bone: only y counts
    W = np.array([[1, 0, 0, 0], [0.5, 0.3, 0, 0.2], [1, 0, 0, 0], [0.2, 0.8, 0, 0], [0.9, 0.1, 0, 0]])
    handed = skin.cut(W, points, sk, 1, 0.0, 0.1)
    assert np.allclose(handed.sum(axis=1), 1)
    assert np.allclose(handed[:, [1, 3]].sum(axis=1), [0, 0, 0.5, 1, 1])  # the parent's up to 0, the joint's from 0.1
    assert np.allclose(handed[3], [0, 1, 0, 0]) and np.allclose(handed[4], [0, 1, 0, 0])  # the joint takes it there


def test_folded_runs_the_joints_share_with_the_angle_round_the_axis_on_the_inner_side():
    sk = eased_skeleton(1)  # the limb's bone points up and bends about x: its inner side is +z
    at = np.radians([18, 45, 90, 135, 180, -90])  # from beside the joint's bone over the inner side, and the outer side
    points = np.stack([np.zeros(6), 1 + 0.05 * np.cos(at), 0.05 * np.sin(at)], axis=1)
    W = np.tile([0.5, 0.3, 0, 0.2], (6, 1))
    folded = skin.folded(W, points, sk, 1, 0.1, 0.2)
    assert np.allclose(folded.sum(axis=1), 1)
    assert np.allclose(folded[:, [1, 3]].sum(axis=1), [0.9, 0.75, 0.5, 0.25, 0, 0.5])  # outside: the field's
    assert np.allclose(folded[1, [1, 3]], [0.45, 0.3])  # the joint's side keeps its proportions
    beyond = np.array([[0.0, 1.0, 0.25]])  # on the inner side, beyond `far`
    assert np.allclose(skin.folded(W[:1], beyond, sk, 1, 0.1, 0.2), W[:1])


def test_joints_that_ease_and_ride_turn_as_worked_out_one_by_one():
    sk = armed_skeleton()
    n = len(sk.names)
    sk = rig.replace(sk, eases={2: [n, n + 1], 3: [n + 2]}, keeps={n + 3: 0, n + 4: 6}, names=[*sk.names, *"abcde"],
                     parents=[*sk.parents, sk.parents[2], sk.parents[2], sk.parents[3], 3, 2])  # fmt: skip
    q = np.random.default_rng(4).normal(size=(n + 5, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    world = lambda q, j: pose.IDENTITY if j < 0 else pose.qmul(world(q, sk.parents[j]), q[j])  # noqa: E731
    for joints in (None, [3]):
        found, expected = pose.eased(sk, q.copy(), joints), q.copy()
        for joint, between in sk.eases.items():
            for step, helper in enumerate(between, start=1):
                if joints is None or joint in joints:
                    expected[helper] = pose.slerp(pose.IDENTITY, q[joint], step / (len(between) + 1))
        for rider, kept in sk.keeps.items():
            turned = world(found, rider)
            assert np.allclose(turned * np.sign(turned @ world(expected, kept)), world(expected, kept), atol=1e-12)
            expected[rider] = found[rider]
        assert np.allclose(found, expected, atol=1e-15)


def test_in_between_joints_take_equal_shares_of_the_rotation(tmp_path):
    sk = eased_skeleton(2)
    q, _ = motion(tmp_path, sk, "{bent: {limb: {flexion: 90}}}").local("bent")
    assert np.allclose(q[sk.index("limb_ease1")], pose.quat((1, 0, 0), 30))
    assert np.allclose(q[sk.index("limb_ease2")], pose.quat((1, 0, 0), 60))


def test_a_hop_lifts_the_figure_on_the_way_to_its_key(tmp_path):
    sk = chain_skeleton()
    path = tmp_path / "motion.yaml"
    path.write_text(
        "poses:\n  rest: {}\nclips:\n  jump:\n    keys:\n      - [0.0, rest]\n      - [1.0, rest, {hop: 0.1}]\n"
        "      - [2.0, rest]\n"
    )
    _, _, lift = pose.Motion(sk, path).sample("jump")
    assert np.isclose(lift[15], 0.1) and np.isclose(lift[0], 0) and np.isclose(lift[30], 0)
    assert not lift[30:].any()  # no hop on the way to the last key


def test_restricted_weights_keep_allowed_joints_and_borrow_where_there_are_none():
    W = np.array([[0.5, 0.5, 0.0], [0.0, 0.2, 0.8], [0.0, 0.0, 1.0]])
    V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.1, 0.0, 0.0]])
    kept = skin.restrict(W, [0, 1], V)
    assert np.allclose(kept[0], [0.5, 0.5, 0]) and np.allclose(kept[1], [0, 1, 0])
    assert np.allclose(kept[2], kept[1])  # nothing allowed there: it takes the nearest vertex that has


def test_smoothing_together_makes_neighbours_agree_and_bones_hold_their_weights():
    a = tiny_model().layers["muscles"]
    V, F = a.V.astype(np.float64), a.F.astype(np.int64)
    beside = V + [0.103, 0.0, 0.0]  # a second column 3 mm beside the first
    one, other = np.tile([1.0, 0.0], (len(V), 1)), np.tile([0.0, 1.0], (len(V), 1))
    zone = np.zeros(len(V), bool)
    mirror = np.arange(2)
    alone = skin.smooth_together([(V, F, one, 0, zone, False)], [], mirror, 3)
    assert np.allclose(alone[0], one)  # nothing to even out
    w1, w2 = skin.smooth_together([(V, F, one, 0, zone, False), (beside, F, other, 0, zone, False)], [], mirror, 3)
    assert np.allclose(w1.sum(1), 1) and np.allclose(w2.sum(1), 1)
    facing = V[:, 0] > 0  # the side of the first column that touches the second
    assert (w1[facing, 1] > 0.1).all() and (w2[~facing, 0] > 0.1).all()
    apart, _ = skin.smooth_together([(V, F, one, 0, zone, False), (beside, F, other, 1, zone, False)], [], mirror, 3)
    assert np.allclose(apart, one)  # another limb that merely touches: no exchange
    bone = np.array([0.0, 1.0])
    (pulled,) = skin.smooth_together([(V, F, one, 0, zone, False)], [(beside, F, bone, False, False)], mirror, 3)
    assert (pulled[facing, 1] > 0.1).all()  # the bone pulls the tissue lying on it
    on_it = V + [0.1015, 0.0, 0.0]  # 1.5 mm beside the column
    (kept,) = skin.smooth_together([(V, F, one, 0, zone, False)], [(on_it, F, bone, False, True)], mirror, 3)
    assert np.allclose(kept[facing], bone)  # a bone that holds its tissue gives it its own weights for good
    assert (kept[~facing, 0] > 0.3).all()  # the far side is only evened out against it
    holding = [(on_it, F, bone, False, True)]
    (free,) = skin.smooth_together([(V, F, one, 0, zone, False)], holding, mirror, 3, unheld=[0])
    assert (free[facing, 1] > 0.1).all() and (free[facing, 1] < 0.99).all()  # unheld: only evened out against it


def test_surface_points_leave_no_gap_wider_than_their_spacing():
    V, F = box((0.0, 0.0, 0.0), (0.01, 0.02, 0.03))
    points, on = meshops.surface_points(V, F, 0.002)
    a, b, c = (V[F[on, k]] for k in range(3))
    assert np.allclose(np.einsum("ij,ij->i", points - a, np.cross(b - a, c - a)), 0)  # each on the face named
    rng = np.random.default_rng(0)
    corners = V[F[rng.integers(len(F), size=300)]]
    anywhere = np.einsum("nc,ncx->nx", rng.dirichlet([1, 1, 1], size=300), corners)
    assert cKDTree(points).query(anywhere)[0].max() < 0.002


def test_a_bone_holds_the_tissue_lying_on_it_and_shares_it_with_a_bone_beside_it():
    plate = box((0.0, 0.0, 0.0), (0.05, 0.05, 0.01))  # its top is at z = 10 mm
    w, mirror = np.array([0.0, 1.0]), np.arange(2)
    above = np.array([[0.025, 0.025, z] for z in (0.011, 0.014, 0.02)])  # 1, 4 and 10 mm above it
    hold, W = skin.held(above, [(*plate, w, False, True)], mirror)
    assert np.allclose(hold, [1.0, 0.5, 0.0], atol=0.03)
    assert np.allclose(W[:2], w)
    # a second bone 1 mm above the first point takes half of it, and holds none of it itself
    other = (*box((0.0, 0.0, 0.012), (0.05, 0.05, 0.02)), np.array([1.0, 0.0]), False, False)
    hold, W = skin.held(above[:1], [(*plate, w, False, True), other], mirror)
    assert np.isclose(hold[0], 0.5, atol=0.03) and np.allclose(W[0], w)
    assert not skin.held(above, [other], mirror)[0].any()


def test_the_left_twin_of_a_bone_holds_the_left_tissue_with_the_twins_swapped():
    V, F = box((-0.15, 0.0, 0.0), (-0.1, 0.05, 0.01))  # on the right
    points = np.array([[-0.125, 0.025, 0.011], [0.125, 0.025, 0.011]])
    hold, W = skin.held(points, [(V, F, np.array([0.0, 1.0, 0.0]), True, True)], np.array([0, 2, 1]))
    assert np.allclose(hold, 1.0) and np.allclose(W, [[0, 1, 0], [0, 0, 1]])


def test_a_hanging_arm_points_down_whatever_the_trunk_does(tmp_path):
    sk = armed_skeleton()
    sk.axes["trunk"] = {"side_bend": np.array([0.0, 0.0, -1.0])}
    q, _ = motion(tmp_path, sk, "{lean: {hang: [arm], trunk: {side_bend: 30}}}").local("lean")
    for side in ("_r", "_l"):
        down = arm_direction(sk, q, side)
        assert np.allclose(down / np.linalg.norm(down), [0, -1, 0], atol=1e-9)


def test_a_hanging_arm_rests_against_the_body_instead_of_passing_through_it(tmp_path):
    from tests.shapes import armed_model

    m = armed_model()  # a broad hip block below the shoulders: an arm hanging straight down would be inside it
    sk = m.skeleton
    path = tmp_path / "motion.yaml"
    path.write_text("poses: {stand: {hang: [arm]}}\nclips: {}\n")
    free, _ = pose.Motion(sk, path).local("stand")
    resting, _ = pose.Motion(sk, path, body=pose.Body(m, step=1)).local("stand")
    assert np.allclose(arm_direction(sk, free, "_r") / 0.3, [0, -1, 0], atol=1e-9)
    out = arm_direction(sk, resting, "_r") / 0.3
    assert out[0] < -0.2 and out[1] < 0  # swung out to the right, still pointing down
    assert np.allclose(arm_direction(sk, resting, "_l"), out * 0.3 * [-1, 1, 1], atol=1e-6)


def test_a_following_joint_keeps_pointing_at_its_point_on_the_leader(tmp_path):
    from pipeline import rig

    positions = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    axes = {"trunk": {}, "strut": {}, "blade": {"turn": np.array([0.0, 0.0, 1.0])}}
    point = np.array([1.0, 1.0, 0.0])  # on the blade, straight above its joint
    sk = rig.Skeleton(["trunk", "strut", "blade"], [-1, 0, 0], positions, axes, {}, np.arange(3), {}, {},
                      {1: (2, point)})  # fmt: skip
    q, _ = motion(tmp_path, sk, "{p: {blade: {turn: 90}}}").local("p")
    # the quarter turn carries the point to the origin; the strut, which pointed along +x at it, now points down
    assert np.allclose(pose.qrotate(q[1], [1.0, 0.0, 0.0]), [0.0, -1.0, 0.0], atol=1e-9)


def test_the_fingers_round_the_bar_stay_together_at_their_joints():
    # the shipped rig and grip: a bone parts from the one before it where its joint lies off the line it turns
    # about (turned as a row of four about one line, the little finger's last bone was 15 mm off)
    from pipeline import catalog, rig, sources
    from pipeline.paths import CACHE

    if not all((CACHE / "sources" / s["file"]).exists() for s in sources.SOURCES.values()):
        pytest.skip("needs the BodyParts3D source files in .cache/sources")
    sk = rig.build()
    structures = {s.id: s for s in catalog.load()}
    q, _ = pose.Motion(sk).local("bar_grip")
    matrices = pose.skin_matrices(sk, pose.world_matrices(sk, q))
    rules = sk.config["binding"]["rigid"]

    def bone(key):
        return matrices[sk.index(rig._rigid_rule(rules, "hand_bones", key) + "_r")]

    for finger in "2345":
        chain = [f"MC{finger}", f"PP{finger}", f"MP{finger}", f"DP{finger}"]
        for near, far in zip(chain, chain[1:]):
            parts = [rig._points(structures, [f"hand_bones/{key}"]) for key in (far, near)]
            centre = np.append(rig._between(*parts), 1.0)  # the finger's own joint, carried by both bones
            apart = np.linalg.norm(bone(near) @ centre - bone(far) @ centre)
            assert apart < 0.005, f"{near} and {far} {apart * 1000:.1f} mm apart"
