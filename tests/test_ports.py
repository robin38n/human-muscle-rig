import json

import numpy as np
import pytest

from pipeline import anchors, build, examples, pack, placing, ports, pose, verify
from pipeline.paths import DIST

META = DIST / f"{build.NAME}.json"
built = pytest.mark.skipif(not META.exists(), reason="build the model first")


def shipped():
    meta = json.loads(META.read_text(encoding="utf-8"))
    return meta, json.loads((DIST / meta["files"]["ports"]).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def rigged(m):
    return m, pose.Motion.of(m)


@pytest.fixture(scope="module")
def drawn(m, release):
    return pack.figure(m, release.head)


@built
def test_the_file_is_small():
    meta, _ = shipped()
    size = (DIST / meta["files"]["ports"]).stat().st_size
    assert size < 2_100_000, "the app's download budget: raise it only in a commit of its own that says why"


@built
def test_the_pipeline_writes_the_file_again_byte_for_byte(rigged, drawn):
    m, motion = rigged
    meta, _ = shipped()
    again = examples.dumps(ports.reference(m, ports.cases(motion), drawn))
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


def kinds(entry):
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
    assert outside["squat_stand"] == {}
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
    used = {(joint, r) for p in poses.values() for joint, angles in p["angles"].items() for r, a in angles.items() if a}
    assert used == {(j["name"], r) for j in meta["joints"] if not j.get("driven") for r in j["dof"]}
    named = [n for spec in written.values() for section in ("angles", "chains") for n in spec.get(section, {})]
    assert any(n in chains for spec in written.values() for n in spec.get("angles", {}))
    assert any(spec.get("chains") for spec in written.values())
    assert any(n not in joints and n not in chains for n in named)
    assert any("base" in spec for spec in written.values())
    assert not any("hang" in spec for spec in written.values())
    holds = [p.get("hold", {}) for p in poses.values()] + [
        h["hold"] for c in clips.values() for h in c.get("holds", ())
    ]
    assert {t["kind"] for hold in holds for t in hold.values()} == {"point", "line", "plane", "pin"}
    assert len({t["prop"] for hold in holds for t in hold.values() if t["kind"] == "plane"}) > 1
    assert any(hold.get("body", {}).get("prop") not in (None, "floor") for hold in holds)
    resting = [meta["anchors"][a] for a in data["surfaces"]["points"] if a != "floor"]
    assert any("joint" not in a for a in resting) and any("within" in a for a in resting)
    assert any("hold" not in p for p in poses.values()) and any(spec.get("lift") for spec in written.values())
    assert any(turned(p["turn"]) for p in poses.values())
    assert any(turned(t) for c in clips.values() for t in c["turns"])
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
    keys = [k for c in data["motion"]["clips"].values() for k in c["keys"]]
    assert any(k.get("pass") for k in keys) and any(k.get("hop") for k in keys)
    assert any(len(c.get("holds", ())) > 1 for c in clips.values()) and any(c.get("reach") for c in clips.values())
    firsts = [c["holds"][:2] for c in clips.values() if c.get("holds")]
    assert any(len(h) > 1 and h[1]["time"] == 0 and "pin" in kinds(h[1]) - kinds(h[0]) for h in firsts)
    assert any(kinds(h[0]) == {"pin"} for h in firsts)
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
    on_rings = [t for hold in holds for t in hold.values() if t.get("tilt")]
    assert on_rings and any(p.get("rings") for p in poses.values()) and any(p.get("bands") for p in poses.values())
    assert any("swing" in t for spec in written.values() for t in spec.get("hold", {}).values() if isinstance(t, dict))
    assert any(spec.get("plumb") for spec in written.values())
    plumbed = [n for n, c in clips.items() if c.get("plumb") and not all(k["plumb"] for k in c["plumb"])]
    assert any(
        c.get("reach") and any(k.get("pass") for k in motion_clips[n]["keys"]) for n, c in clips.items() if n in plumbed
    )
    assert any("from" in t for c in clips.values() for h in c.get("holds", ()) for t in h["hold"].values())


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
    index = {j["name"]: k for k, j in enumerate(meta["joints"])}
    anchor = meta["anchors"].get(name)
    out = []
    for layer in meta["layers"]:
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
def test_the_surface_rule_takes_from_the_glb_the_points_the_pipeline_rests_with(rigged, drawn):
    m, motion = rigged
    meta, data = shipped()
    gltf, accessor = verify.read_glb(DIST / meta["files"]["glb"])
    surfaces = data["surfaces"]
    assert surfaces["vertices"] == {name: len(layer.V) for name, layer in drawn.layers.items()}
    for name in set(drawn.layers) - {"shell"}:
        own = drawn.layers[name].V
        assert np.array_equal(own, m.layers[name].V[: len(own)]), name
    for name, count in surfaces["points"].items():
        P, J, W = taken(name, meta, surfaces, gltf, accessor)
        anchor = motion.anchors.get(name)
        picks = []
        for layer in drawn.layers.values():
            pick = (
                np.arange(0, len(layer.V), placing.FLOOR_STEP)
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
