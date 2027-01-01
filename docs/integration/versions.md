# Versions

For an app that pins a release, keeps motion or muscle lists of its own, or moves to the next release: what a version number promises, how to tell whether baked motion still fits, and what changes.

The release version follows SemVer on this contract. Major: a structure ID, joint name, the rest pose or the palette layout changed, or how the key of the skeleton is computed, or files were left out. Minor: structures, joints, clips, poses, equipment, files or metadata fields were added. Patch: mesh, weights or shading improved. Palette cells are never renumbered. Pin a version and check the files against `human-muscle-rig.SHA256SUMS`. What each release brought: [CHANGELOG](../../CHANGELOG.md). The male figure's key of the skeleton is the same in 1.0.0, 1.1.0 and 1.1.1, so motion baked against one fits all three.

## From 1.1 to 1.2

- **Another skeleton, so another key.** 118 joints instead of 76. The 76 keep their names and places, but shoulder blade and collarbone hang on three new ones on either side, `girdle`, `shoulder` (which a pose may turn: a hang and a shrug draw it up) and `acromion`, and 36 more ride on bones to carry the muscles across the shoulder ([Shoulder rhythm, Riders](poses.md#six-rules-beside-the-angles)). Motion baked on 1.1 or before has to be baked again: on this model its raised arms cross over the head and holes open at the shoulders. Files of the two releases do not go together, and an app that turns named angles into rotations itself follows the two rules.
- **A face**, in files of its own ([Face](face.md)). The figure's files hold the same four layers as before, with the smooth head; the `complete` files hold the figure with its face.
- **Other ranges** for the spine, neck, hip, foot, thumb and the turn of the upper arm, and rules for what the joints leave each other (`jointRules`, `contact`): a pose inside the old ranges can lie outside of what a body can take ([Limits of a pose](limits.md)).
- **Elbows that reach** do not bend back past straight, as knees did not already, and a limb's step drops singular values under 10⁻⁶ of the largest, not 10⁻⁹: with an elbow at that bound the smaller cut sends the arm to the ends of its joints ([Limbs that reach](placing.md#limbs-that-reach)). The turn that brings a figure to its holds drops those under 10⁻³ ([Placing](placing.md)).
- **A stretch counts from standing at ease,** where that is longer than the rest pose: standing no longer shows the supinator as stretched ([The stretch of a pose](roles-and-stretch.md#the-stretch-of-a-pose)).
- **Another grip.** The point `palm` lies 5 mm further from the hand and the fingers of `bar_grip` are fitted anew: every part of the hand stands about 2 mm off a bar instead of touching it.

## From 1.2 to 1.3

- **Four more joints, so another key.** `fibula_head_r` and `_l`, then `kneecap_r` and `_l` stand at the end of the list, so the 118 before them keep their numbers. Motion baked on 1.2 has to be baked again.
- **The kneecap has a joint of its own.** It was fixed to the shin; now it hangs on the joint in between, `shin_ease1`, and glides over the end of the thigh bone. Its `ease` entry is that of an in-between joint ([In-between joints](poses.md#six-rules-beside-the-angles)), so an app that follows that rule for every joint with such an entry needs no change. Without a turn for these two the kneecap stays behind as the knee bends.
- **The elbow turns about the middle of the spool** at the end of the upper arm bone: `forearm_r`, `_l` and their in-between joints `forearm_ease1` lie 5.9 mm elsewhere at rest, 5.1 in the female body. An app that reads the joints from the files needs no change.
- **The knee bends about another axis,** about which the shin rolls on the thigh bone and no longer sinks into it: `shin_r`, `_l` and `shin_ease1` lie 8.6 mm elsewhere at rest, 10.0 in the female body. A point that an app keeps relative to the shin has to move with it, as the anchors `knee` and `shin` did.
- **Collarbone and blade turn about other axes** with a raised arm, so that the blade glides round the ribs. An app that works out the shoulder rhythm itself reads the axes and `drivers.shoulder_rhythm` from the metadata.
- **Other ranges, and each body has its own.** They are counted between the bones and taken from measured people. `limits` has `rest` where the bones are bent in the rest pose ([Limits](poses.md#named-angles)). Elbow and fingers can be straightened. Outside lie now, among others, an elbow bent past 138 (142 in the female body), a thigh raised past 143 (148), an arm more than 100 behind the body, a wrist more than 103 back and a blade turned up at will by more than 20.
- **The upper arm turns about an axis of its own.** `bone` of `jointRules.arms` is that axis and no longer the line to the elbow, and the shoulder rhythm takes it as the arm's direction ([Limits of a pose](limits.md), [Shoulder rhythm](poses.md#six-rules-beside-the-angles)). An app that works these rules out itself reads it from the metadata.
- **An arm is refused** that meets its target only with the shoulder or the elbow beyond their rules ([Limbs that reach](placing.md#limbs-that-reach)).
- **The outer hamstring has one too.** The `fibula_head` joints ride on the shin and carry the outer hamstring over the bent knee; an app that sets the riders by their rule ([Riders](poses.md#six-rules-beside-the-angles)) sets them too. Without a turn for these two the outer hamstring runs forward through the thigh once the knee bends by some 30 degrees.

## The key of the skeleton

`compatibility.skeletonSha256` in `human-muscle-rig.json` tells an app whether motion baked against one build of the model fits another: the baked frames, the compact clip files and the muscle lists an app keeps depend on the joints and their rest positions, on the ids of the structures and on the anchors that place a body on equipment, and on nothing else. Two builds with the same key take the same baked motion; with another key it has to be checked or baked again.

The key is the SHA-256, as 64 lowercase hex digits, of the UTF-8 bytes of the canonical JSON of the array `[joints, structureIds, anchors]`, taken from the same file:

- `joints`: the metadata's `joints` in their order, each `[name, path, parent, position]` (`parent` is null for the root, `position` the three numbers as written);
- `structureIds`: the `id` of every entry of `structures`, sorted by their UTF-8 bytes;
- `anchors`: the top-level `anchors` value as it is, null when there is none.

Canonical JSON is what Python's `json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)` writes: no whitespace; object keys sorted by UTF-8 bytes; in strings `\"`, `\\`, `\b \f \n \r \t` and `\u00xx` with lowercase hex for any other character below U+0020, everything else as it is; an integer as its digits, a float by Python's `repr` (the shortest digits that read back the same: `0.0`, `-0.0`, `8.4e-05`, `1e+22`); a number is an integer or a float as its text in the source says (`0` and `0.0` differ). The whole definition in Python (`pipeline/metadata.py`, `skeleton_key`):

```python
joints = [[j["name"], j["path"], j.get("parent"), j["position"]] for j in meta["joints"]]
ids = sorted(s["id"] for s in meta["structures"])
value = [joints, ids, meta.get("anchors")]
text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
key = hashlib.sha256(text.encode("utf-8")).hexdigest()
```

What moves the key: a joint's name, path, parent or position, the joints' order, a joint added or removed, a structure id added, removed or renamed, any change in the anchors. What does not: poses and clips (the examples), limits, degrees of freedom, masses, groups, names and texts, the palette, the lighter model's description, the file list, the version. An app that computes the key itself reads numbers as the file writes them and writes floats as Python does; `tests/test_metadata_contract.py` pins the key of a file with every kind of value (integers and floats, `-0.0`, exponents, escapes, non-ASCII text, a number past 64 bits) for a port to hold itself to.

## The build record

`human-muscle-rig.build.json` (`files.build`) says what an app copied when it took the release:

```json
{
 "name": "human-muscle-rig",
 "version": "1.2.0",
 "commit": "0123456789abcdef0123456789abcdef01234567",
 "modified": false,
 "builtAt": "2026-12-03T21:30:00Z",
 "metadataSha256": "…",
 "skeletonSha256": "…"
}
```

`commit` is the repository's HEAD when the files were built and `modified` whether `git status` showed changes then (untracked files count, ignored ones do not), so a release built from uncommitted work says so; both are null outside a git checkout. `builtAt` is UTC. `metadataSha256` is the hash of `human-muscle-rig.json` as shipped and `skeletonSha256` its `compatibility` key. The record is the one file of the release that differs between two builds of the same sources (its time), and no other file holds or reads it, so `human-muscle-rig.SHA256SUMS` lists it like the rest while every other line stays the same. Compare builds by the metadata's hash and the skeleton key, not by the record's own.
