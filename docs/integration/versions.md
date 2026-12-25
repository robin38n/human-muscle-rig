# Versions

For an app that pins a release, keeps motion or muscle lists of its own, or moves to the next release: what a version number promises, how to tell whether baked motion still fits, and what changes.

The release version follows SemVer on this contract. Major: a structure ID, joint name, the rest pose or the palette layout changed, or how the key of the skeleton is computed, or files were left out. Minor: structures, joints, clips, poses, equipment, files or metadata fields were added. Patch: mesh, weights or shading improved. Palette cells are never renumbered. Pin a version and check the files against `human-muscle-rig.SHA256SUMS`. What each release brought: [CHANGELOG](../../CHANGELOG.md). The male figure's key of the skeleton is the same in 1.0.0, 1.1.0 and 1.1.1, so motion baked against one fits all three.

## From 1.1 to the next release

- **Another skeleton, so another key.** 128 joints instead of 76. The 76 keep their names and places, but shoulder blade and collarbone hang on three new ones on either side, `girdle`, `shoulder` (which a pose may turn: a hang and a shrug draw it up) and `acromion`, and 46 more ride on bones to carry the muscles across the shoulder ([Shoulder rhythm, Riders](poses.md#six-rules-beside-the-angles)). Motion baked on 1.1.0 has to be baked again; an app that turns named angles into rotations itself follows the two rules.
- **A face**, in files of its own ([Face](skin-and-face.md#face)). The figure's files hold the same four layers as before, with the smooth head.
- **Skin with hair, and fat**, in files of their own ([The cover](skin-and-face.md)), and files with all of it (`complete`).
- **Other ranges** for the spine, neck, hip, thumb and the turn of the upper arm, and rules for what the joints leave each other (`jointRules`, `contact`): a pose inside the old ranges can lie outside of what a body can take ([Limits of a pose](limits.md)).
- **Elbows that reach** do not bend back past straight, as knees did not already, and a limb's step drops singular values under 10⁻⁶ of the largest, not 10⁻⁹: with an elbow at that bound the smaller cut sends the arm to the ends of its joints ([Limbs that reach](placing.md#limbs-that-reach)). The turn that brings a figure to its holds drops those under 10⁻³ ([Placing](placing.md)).
- **A looser grip.** The point `palm` lies 10 mm further from the hand and the fingers of `bar_grip` close less, so that a hand with skin holds a bar; without skin the fingers stay 2 to 7 mm off it.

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
 "version": "1.1.1",
 "commit": "0123456789abcdef0123456789abcdef01234567",
 "modified": false,
 "builtAt": "2026-12-03T21:30:00Z",
 "metadataSha256": "…",
 "skeletonSha256": "…"
}
```

`commit` is the repository's HEAD when the files were built and `modified` whether `git status` showed changes then (untracked files count, ignored ones do not), so a release built from uncommitted work says so; both are null outside a git checkout. `builtAt` is UTC. `metadataSha256` is the hash of `human-muscle-rig.json` as shipped and `skeletonSha256` its `compatibility` key. The record is the one file of the release that differs between two builds of the same sources (its time), and no other file holds or reads it, so `human-muscle-rig.SHA256SUMS` lists it like the rest while every other line stays the same. Compare builds by the metadata's hash and the skeleton key, not by the record's own.
