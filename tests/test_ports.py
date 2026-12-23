"""Reference data for ports of the pose rules (ADR 18): the pipeline computes what the file holds, its cases use
every rule, and the rule for the surface points takes from the GLB exactly the points the pipeline rests with."""

import json
import re

import numpy as np
import pytest

from pipeline import anchors, build, examples, ports, verify
from pipeline.paths import BUILD, DIST, ROOT

META = DIST / f"{build.NAME}.json"
built = pytest.mark.skipif(not META.exists(), reason="build the model first")
pickled = pytest.mark.skipif(not (BUILD / "model.pkl").exists(), reason="build the model first")


def shipped():
    meta = json.loads(META.read_text(encoding="utf-8"))
    return meta, json.loads((DIST / meta["files"]["ports"]).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def rigged():
    from pipeline import model, pose

    m = model.build(lambda *_: None)
    return m, pose.Motion.of(m)


@built
def test_the_file_is_small_and_summed_with_the_release():
    meta, _ = shipped()
    # a budget for what the app downloads, not a property of the rig: raise it in a commit of its own that says why
    assert (DIST / meta["files"]["ports"]).stat().st_size < 1_050_000
    assert f"  {meta['files']['ports']}\n" in (DIST / f"{build.NAME}.SHA256SUMS").read_text()


@built
@pickled
def test_the_pipeline_writes_the_file_again_byte_for_byte(rigged):
    m, motion = rigged
    meta, _ = shipped()
    again = examples.dumps(ports.reference(m, ports.cases(motion)))
    assert again == (DIST / meta["files"]["ports"]).read_text(encoding="utf-8")


@built
def test_the_examples_in_it_are_the_metadatas_poses():
    meta, data = shipped()
    for name in ports.EXAMPLES:
        case, baked = data["poses"][name], meta["poses"][name]
        assert case.get("hold") == baked.get("hold") and case.get("setup") == baked.get("setup"), name
        assert set(case["rotations"]) == set(baked["rotations"]), name
        for joint, q in case["rotations"].items():
            assert np.abs(np.subtract(q, baked["rotations"][joint])).max() < 1e-5, f"{name}: {joint}"
        assert np.abs(np.subtract(case["rootTranslation"], baked["rootTranslation"])).max() < 1e-5, name


def turned(q):
    return abs(q[3]) < 1 - 1e-9


PIN_KIND = "pin"


def kinds(entry):
    """The kinds of the targets of a clip's hold."""
    return {t["kind"] for t in entry["hold"].values()}


@built
def test_the_poses_lie_outside_of_every_range_rule_and_shape_somewhere_and_some_rotations_have_less_room():
    meta, data = shipped()
    outside = data["limits"]["poses"]
    assert set(outside) == set(data["poses"])
    found = {level: {b["rule"] for p in outside.values() for b in p.get(level, ())} for level in ("easy", "limit")}
    rules = {rule["name"]: rule for rule in meta["jointRules"]["rules"]}
    assert found["limit"] == {"range", "contact", *rules}
    tables = {n: [t for p in r["parts"] for end in ("min", "max") for t in p.get(end, ())] for n, r in rules.items()}
    eased = {name for name, ends in tables.items() if any("easy" in t for t in ends)}
    assert eased <= found["easy"]
    assert outside["squat_stand"] == {}  # an example stands within all of them
    ranges = {j["name"]: j.get("limits", {}) for j in meta["joints"]}
    less = 0
    for room in data["limits"]["room"]:
        now = data["poses"][room["pose"]]["angles"].get(room["joint"], {}).get(room["rotation"], 0)
        for level in ("easy", "limit"):
            (low, high), (first, last) = room[level], ranges[room["joint"]][room["rotation"]][level]
            assert min(first, now) - 1e-6 <= low <= now <= high <= max(last, now) + 1e-6
            less += low > first + 1 or high < last - 1
    assert less > 5


@built
def test_the_cases_use_every_rule():
    meta, data = shipped()
    written, poses, clips = data["motion"]["poses"], data["poses"], data["clips"]
    joints, chains = {j["name"] for j in meta["joints"]}, meta["chains"]
    # every rotation of every joint away from 0 somewhere
    used = {(joint, r) for p in poses.values() for joint, angles in p["angles"].items() for r, a in angles.items() if a}
    # but for those that only a rule turns
    assert used == {(j["name"], r) for j in meta["joints"] if not j.get("driven") for r in j["dof"]}
    named = [n for spec in written.values() for section in ("angles", "chains") for n in spec.get(section, {})]
    assert any(n in chains for spec in written.values() for n in spec.get("angles", {}))  # a chain by one angle
    assert any(spec.get("chains") for spec in written.values())  # and by one for each joint
    assert any(n not in joints and n not in chains for n in named)  # twins
    assert any("base" in spec for spec in written.values())
    assert not any("hang" in spec for spec in written.values())  # the pipeline's alone
    # every kind of hold, on the floor and on a prop, regions and `within` among them, and the floor rule
    holds = [p.get("hold", {}) for p in poses.values()] + [
        h["hold"] for c in clips.values() for h in c.get("holds", ())
    ]
    assert {t["kind"] for hold in holds for t in hold.values()} == {"point", "line", "plane", "pin"}
    assert len({t["prop"] for hold in holds for t in hold.values() if t["kind"] == "plane"}) > 1
    resting = [meta["anchors"][a] for a in data["surfaces"]["points"] if a != "floor"]
    assert any("joint" not in a for a in resting) and any("within" in a for a in resting)
    assert any("hold" not in p for p in poses.values()) and any(spec.get("lift") for spec in written.values())
    # a root turned on hands and feet, in a pose and in a clip
    assert any(turned(p["turn"]) for p in poses.values())
    assert any(turned(t) for c in clips.values() for t in c["turns"])
    # legs that reach, and a pose that bends none because a pin holds its balls
    legs = ("thigh_r", "shin_r", "foot_r")

    def bent(p):
        rest = [0.0, 0.0, 0.0, 1.0]
        return any(
            np.abs(np.subtract(p["rotations"].get(j, rest), p["solved"].get(j, rest))).max() > 1e-4 for j in legs
        )

    reaching = [
        name for name, spec in written.items() if "reach" in spec or "reach" in written.get(spec.get("base"), {})
    ]
    assert any(bent(poses[name]) for name in reaching) and not all(bent(poses[name]) for name in reaching)
    # clips: keys passed, a hop, holds that change, legs that reach
    keys = [k for c in data["motion"]["clips"].values() for k in c["keys"]]
    assert any(k.get("pass") for k in keys) and any(k.get("hop") for k in keys)
    assert any(len(c.get("holds", ())) > 1 for c in clips.values()) and any(c.get("reach") for c in clips.values())
    # pins from the first key: where its pose's own hold puts the figure, and where the floor rule does
    firsts = [c["holds"][:2] for c in clips.values() if c.get("holds")]
    assert any(len(h) > 1 and h[1]["time"] == 0 and PIN_KIND in kinds(h[1]) - kinds(h[0]) for h in firsts)
    assert any(kinds(h[0]) == {PIN_KIND} for h in firsts)
    # a limb that reaches let go, a reach a key ends before the last, and a flight (a hold that holds nothing) that
    # lands in another pose than it left
    motion_clips = data["motion"]["clips"]
    assert any(c.get("reach") and any(k.get("letGo") for k in motion_clips[n]["keys"]) for n, c in clips.items())
    assert any(
        not r["reach"] and r["time"] < motion_clips[n]["keys"][-1]["time"]
        for n, c in clips.items()
        for r in c.get("reach", ())
    )
    assert any(not h["hold"] for c in clips.values() for h in c.get("holds", ()))
    assert any(
        len({k["pose"] for k in motion_clips[n]["keys"]}) > 1 and any(not h["hold"] for h in c.get("holds", ()))
        for n, c in clips.items()
    )
    # a ring held swung and leaning, drawn where the hand holds it, and a band drawn between its ends (ADR 40)
    on_rings = [t for hold in holds for t in hold.values() if t.get("tilt")]
    assert on_rings and any(p.get("rings") for p in poses.values()) and any(p.get("bands") for p in poses.values())
    assert any("swing" in t for spec in written.values() for t in spec.get("hold", {}).values() if isinstance(t, dict))
    # placed by gravity: poses, and a clip whose keys that stop say whether, with a key passed among them (ADR 41)
    assert any(spec.get("plumb") for spec in written.values())
    plumbed = [n for n, c in clips.items() if c.get("plumb") and not all(k["plumb"] for k in c["plumb"])]
    assert any(
        c.get("reach") and any(k.get("pass") for k in motion_clips[n]["keys"]) for n, c in clips.items() if n in plumbed
    )
    assert any("from" in t for c in clips.values() for h in c.get("holds", ()) for t in h["hold"].values())  # moved


@built
def test_every_clip_has_a_value_for_each_frame():
    _, data = shipped()
    for name, clip in data["clips"].items():
        keys = data["motion"]["clips"][name]["keys"]
        assert clip["frames"] == round(keys[-1]["time"] * clip["fps"]) + 1, name
        for values in (clip["lift"], clip["turns"], clip["rootTranslation"], *clip["sampled"].values()):
            assert len(values) == clip["frames"], name
        assert all(len(frames) == clip["frames"] for frames in clip["rotations"].values()), name


def taken(name, meta, surfaces, gltf, accessor):
    """The surface points of an anchor, or of the floor rule, as docs/INTEGRATION.md "Testing a port" takes them: from
    the GLB and the metadata alone."""
    index = {j["name"]: k for k, j in enumerate(meta["joints"])}
    anchor = meta["anchors"].get(name)
    out = []
    for layer in meta["layers"]:
        if layer.get("cover"):
            continue
        primitive = gltf["meshes"][0]["primitives"][layer["index"]]
        assert primitive["extras"]["layer"] == layer["id"]
        n = surfaces["vertices"][layer["id"]]
        P, J, W = (accessor(primitive["attributes"][a])[:n] for a in ("POSITION", "JOINTS_0", "WEIGHTS_0"))
        if anchor is None:
            keep = np.arange(n) % surfaces["floorStep"] == 0
        else:
            keep = (W.astype(np.float64) * np.isin(J, [index[j] for j in anchor["region"]])).sum(axis=1) > 0.5
            if "within" in anchor:
                at = np.add(meta["joints"][index[anchor["joint"]]]["position"], anchor["offset"])
                keep &= np.linalg.norm(P.astype(np.float64) - at, axis=1) < anchor["within"]
        out.append((P[keep], J[keep], W[keep]))
    return [np.concatenate(part) for part in zip(*out)]


@built
@pickled
def test_the_surface_rule_takes_from_the_glb_the_points_the_pipeline_rests_with(rigged):
    m, motion = rigged
    meta, data = shipped()
    gltf, accessor = verify.read_glb(DIST / meta["files"]["glb"])
    surfaces = data["surfaces"]
    assert surfaces["vertices"] == {name: len(layer.V) for name, layer in m.layers.items()}
    for name, count in surfaces["points"].items():
        P, J, W = taken(name, meta, surfaces, gltf, accessor)
        anchor = motion.anchors.get(name)
        picks = []
        for layer in m.layers.values():  # as pose.floor_offset and anchors.Anchor.surface take them
            pick = (
                np.arange(0, len(layer.V), ports.FLOOR_STEP)
                if anchor is None
                else anchors.bound_to(layer, anchor.region)
            )
            if anchor is not None and anchor.within:
                point = m.skeleton.positions[anchor.joint] + np.asarray(anchor.offset, float)
                pick = pick & (np.linalg.norm(layer.V - point, axis=1) < anchor.within)
            picks.append((layer.V[pick], layer.joints[pick], layer.weights[pick]))
        V, joints, weights = (np.concatenate(part) for part in zip(*picks))
        assert len(P) == len(V) == count, name
        assert np.array_equal(P, V) and np.array_equal(J, joints) and np.array_equal(W, weights), name


def test_the_swift_of_testing_a_port_is_what_the_realitykit_check_compiles():
    """Every line of Swift under "Testing a port" in docs/INTEGRATION.md, in its order, is in tools/rkcheck's
    Ports.swift (comments aside), which the RealityKit check builds and runs."""
    text = (ROOT / "docs" / "INTEGRATION.md").read_text(encoding="utf-8")
    section = text.split("\n## Testing a port\n", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```swift\n(.*?)```", section, re.S)

    def code(lines):
        return [c for c in (line.split("//")[0].strip() for line in lines) if c]

    source = code((ROOT / "tools" / "rkcheck" / "Sources" / "Ports.swift").read_text(encoding="utf-8").splitlines())
    assert blocks
    for block in blocks:
        at = 0
        for line in code(block.splitlines()):
            assert line in source[at:], f"not in Ports.swift (or not in this order): {line}"
            at = source.index(line, at) + 1
