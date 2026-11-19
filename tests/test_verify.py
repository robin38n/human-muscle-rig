import numpy as np

from pipeline import anchors, export_glb, pose, props, verify
from pipeline.anchors import Anchor
from pipeline.props import Prop
from tests.shapes import INFO, box, chain_skeleton, tiny_model


def test_highlight_fraction_counts_red_also_under_the_xray_veil():
    image = np.full((10, 10, 3), (150, 152, 158), np.uint8)  # muscle grey
    image[:3] = (214, 48, 38)  # the highlight colour
    image[3:5] = (167, 58, 52)  # the same under a 22 % grey veil
    image[5:6] = (232, 226, 205)  # bone
    assert verify.highlight_fraction(image) == 0.5


def test_contacts_notice_a_structure_that_sinks_into_its_neighbour():
    import numpy as np

    from pipeline import model, pose
    from tests.shapes import box, chain_skeleton

    sk = chain_skeleton()
    parts = [(box((-0.05, 0.0, -0.05), (0.05, 0.6, 0.05)), 0), (box((0.052, 0.0, -0.05), (0.15, 0.6, 0.05)), 1)]
    V = np.concatenate([v for (v, _), _ in parts])
    F = np.concatenate([f + 8 * k for k, ((_, f), _) in enumerate(parts)])
    joints = np.zeros((16, 4), np.uint16)
    joints[8:, 0] = 1  # the second column hangs on the joint at y = 0.3
    weights = np.zeros((16, 4), np.float32)
    weights[:, 0] = 1.0
    cell = np.repeat([128, 130], 8).astype(np.uint16)
    shade = np.ones(16, np.float32)
    normals = np.zeros((16, 3), np.float32)
    layer = model.Layer("muscles", V.astype(np.float32), normals, model.uv_for(cell, shade), joints, weights,
                        F.astype(np.uint32), cell, shade)  # fmt: skip
    contacts = verify.Contacts(model.Model(sk, {"muscles": layer}, []))
    assert len(contacts.a) == 8  # the four corners of each of the two faces that touch
    rest = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    assert not contacts.crossed(rest).any()
    turned = rest.copy()
    turned[1] = pose.quat((0, 0, 1), 4)  # tips the second column into the first above the joint
    assert (contacts.crossed(turned) > verify.CROSSING).sum() >= 2


def armed_trunk():
    """A trunk block with an arm hanging 5 cm beside it: upper arm and forearm, the elbow 30 cm above the floor."""
    from pipeline import model, rig
    from tests.shapes import box

    axes = {"trunk": {}, "arm": {}, "forearm": {"flexion": np.array([0.0, 0.0, 1.0])}}
    positions = np.array([[0.0, 0.0, 0.0], [0.17, 0.55, 0.0], [0.17, 0.3, 0.0]])
    config = {"limbs": {"arm": {"joined": 0.0}}}
    sk = rig.Skeleton(["trunk", "arm", "forearm"], [-1, 0, 1], positions, axes, {}, np.arange(3), config)
    parts = [((-0.1, 0.0, -0.06), (0.1, 0.6, 0.06)), ((0.15, 0.32, -0.02), (0.19, 0.55, 0.02))]
    parts.append(((0.15, 0.05, -0.02), (0.19, 0.28, 0.02)))
    Vs, Fs, Js = [], [], []
    for joint, (lo, hi) in enumerate(parts):
        V, F = box(lo, hi)
        # points on the faces, closer together than limb and trunk are apart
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
    cell, shade = np.full(len(V), 128, np.uint16), np.ones(len(V), np.float32)
    layer = model.Layer("muscles", V.astype(np.float32), V.astype(np.float32), model.uv_for(cell, shade), joints,
                        weights, np.concatenate(Fs).astype(np.uint32), cell, shade)  # fmt: skip
    return model.Model(sk, {"muscles": layer}, [])


def test_a_forearm_swung_into_the_trunk_is_measured_and_fails_the_check(tmp_path):
    m = armed_trunk()
    limbs = verify.Limbs(m)
    assert limbs.lower.any() and (~limbs.lower).any()
    rest = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    assert limbs.depth(rest).max() < 1e-3
    inward = rest.copy()
    inward[2] = pose.quat((0, 0, 1), -35)  # the far end of the forearm swings into the middle of the trunk
    depth = limbs.depth(inward)
    assert np.isclose(depth[limbs.lower].max(), 0.06, atol=0.004) and depth[~limbs.lower].max() < 1e-3  # 6 cm thick
    path = tmp_path / "motion.yaml"
    path.write_text("poses:\n  rest: {public: true}\n  reach: {forearm: {flexion: -35}}\n")
    ok, detail = verify.check_limbs(m, [], pose.Motion(m.skeleton, path))
    assert not ok and detail.startswith("pose reach, a limb 6") and "mm in the trunk (limit 10)" in detail


def test_a_key_pose_outside_the_range_of_motion_is_found_public_or_not(tmp_path):
    sk = chain_skeleton()
    path = tmp_path / "motion.yaml"
    path.write_text(
        "poses:\n  rest: {public: true}\n  far: {j1: {flexion: 70}}\n"
        "clips:\n  nod:\n    keys:\n      - [0.0, rest]\n      - [1.0, far]\n"
    )
    ranges = {"j1": {"flexion": {"limit": [-10, 60], "easy": [0, 40]}}}
    assert verify.outside_limits(pose.Motion(sk, path), ranges) == ["pose far: j1.flexion 70 outside -10..60"]


# The column of tiny_model hangs by its top from a bar: joints at y = 0, 0.3 and 0.6, 0.1 wide.
REST = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
HAND = Anchor("hand", joint=2, offset=(0.0, 0.3, 0.0), region=(2,))
BASE = Anchor("base", region=(0,))
BAR = Prop("bar", "cylinder", (0.0, 2.0, 0.0), axis="x", radius=0.05, length=1.0)  # the top's corners touch it


def against(root, setup, held):
    m = tiny_model()
    return verify.against_props(m, verify.Surface(m), REST, np.array(root), {p.id: p for p in setup}, held)


def test_the_surface_poses_every_vertex_as_linear_blend_skinning_does():
    m = tiny_model()
    layer = m.layers["muscles"]
    layer.joints[:, 1] = 1
    layer.weights[:, :2] = np.linspace(0.0, 1.0, len(layer.V))[:, None] * [1, -1] + [0, 1]  # blends of two joints
    q = REST.copy()
    q[1] = pose.quat((1, 0, 0), 30.0)
    matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q, (0.1, 0.2, 0.3)))
    expected = pose.skin(layer.V.astype(np.float64), layer.joints, layer.weights, matrices)
    assert np.abs(verify.Surface(m).posed(matrices) - expected).max() < 1e-12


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
    assert np.isclose(worst["gap"][0], 0.03) and worst["gap"][1] == "hand from bar"  # the hand closes on air
    worst, beyond = against([0.6, 1.1, 0], [BAR], [(HAND, BAR.target(), "bar")])
    assert beyond == ["hand beyond the end of bar"] and worst["miss"][0] < 1e-9


def test_a_body_inside_a_prop_or_the_floor_shows_as_sunk_and_as_pressed_where_it_is_held():
    shelf = Prop("shelf", "box", (0.0, 0.0, 0.0), size=(0.3, 0.06, 0.3))  # its top is 3 cm above the column's foot
    worst, _ = against([0, 0, 0], [shelf], [])
    assert np.isclose(worst["sunk"][0], 0.03) and worst["sunk"][1] == "into shelf"
    assert worst["sunk"][0] > verify.HOLD_LIMITS["sunk"] and worst["pressed"][0] == 0
    worst, _ = against([0, 0, 0], [shelf], [(BASE, shelf.target(), "shelf")])  # standing on it, but 3 cm too low
    assert np.isclose(worst["pressed"][0], 0.03) and worst["sunk"][0] == 0
    assert np.isclose(worst["miss"][0], 0.03) and worst["miss"][1] == "base off shelf"
    worst, _ = against([0, -0.01, 0], [], [])
    assert np.isclose(worst["sunk"][0], 0.01) and worst["sunk"][1] == "into floor"
    worst, _ = against([0, -0.01, 0], [], [(BASE, props.floor(), "floor")])
    assert np.isclose(worst["pressed"][0], 0.01) and worst["sunk"][0] == 0


def built(tmp_path, monkeypatch, bar=BAR, more=(), last_turned=0.0):
    """check_anchors on a GLB and metadata written for the column swinging on the bar."""
    m = tiny_model()
    sk = m.skeleton
    rotations = np.array([REST.copy() for _ in range(5)])
    rotations[:, 1] = [pose.quat((1, 0, 0), angle) for angle in (0, 20, 40, 20, 0)]
    root = anchors.roots(sk, m.layers, rotations, np.zeros(5), [(0, {HAND: BAR.target()})])[1]
    rotations[-1, 0] = pose.quat((0, 1, 0), last_turned)  # about its own axis: the hand stays on the bar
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
    monkeypatch.setattr(verify, "DIST", tmp_path)
    monkeypatch.setattr(verify, "_metadata", lambda: meta)
    return verify.check_anchors(m)


def test_the_check_reads_the_written_clips_and_holds_and_passes_a_figure_on_its_bar(tmp_path, monkeypatch):
    ok, detail = built(tmp_path, monkeypatch)
    assert ok and detail.startswith("6 of 6 poses and frames held; anchors at most 0.0 mm off")


def test_the_check_fails_a_bar_that_is_a_centimetre_off(tmp_path, monkeypatch):
    ok, detail = built(
        tmp_path, monkeypatch, Prop("bar", "cylinder", (0.0, 2.01, 0.0), axis="x", radius=0.05, length=1.0)
    )
    assert not ok and detail.startswith("pose hang: hand off bar by 10.0 mm (limit 5)")


def test_the_check_fails_a_body_that_passes_through_a_prop(tmp_path, monkeypatch):
    shelf = Prop("shelf", "box", (0.0, 1.1, 0.0), size=(0.3, 0.06, 0.3))  # round the foot of the hanging column
    ok, detail = built(tmp_path, monkeypatch, more=[shelf])
    assert not ok and detail.startswith("pose hang: into shelf by 30.0 mm (limit 8)")


def test_the_check_sees_a_single_vertex_in_a_prop(tmp_path, monkeypatch):
    # round one corner of the column's foot, vertex 1: a sample of every third vertex (0, 3, 6) would miss it
    corner = Prop("corner", "box", (0.06, 1.1, -0.06), size=(0.04, 0.04, 0.04))
    ok, detail = built(tmp_path, monkeypatch, more=[corner])
    assert not ok and detail.startswith("pose hang: into corner by 10.0 mm (limit 8)")


def test_the_check_fails_a_looping_clip_that_ends_turned_where_it_began(tmp_path, monkeypatch):
    ok, detail = built(tmp_path, monkeypatch, last_turned=20.0)  # the root back at its place, the body turned
    assert not ok and "swing ends away from where it began by 24.6 mm (limit 1)" in detail


def test_a_patch_on_the_left_must_mirror_its_twin_on_the_right():
    from pipeline import meshops, model

    V, F = box((-0.2, 0.0, -0.05), (-0.1, 0.3, 0.05))  # the right side lies at negative x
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
