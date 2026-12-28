"""Checks on what the tissue worked out before gives the model (ADR 62): that it still fits the meshes it was made for,
that the clips take the shapes in step with their joints, and that the model poses the muscles as the tissue rests.
"""

import numpy as np

from .. import forms, lattice, meshops, pose
from ..paths import DIST
from . import files

VOLUME = 0.02  # of a muscle's volume at rest that a pose may add or take (specification 4.1)
# of a shape, that the GLB's keys may be off its joints' rotations: thrice what reduce.py lets one leave out, as the
# rotations are read back between keys too
STEP = 0.006


def check_shapes_in_step():
    """Every frame of every clip in the GLB takes of each shape what the metadata says its joints' rotations ask for."""
    meta = files._metadata()
    if not meta.get("shapes"):
        return True, "the figure has no shapes"
    named = [j["name"] for j in meta["joints"]]
    parts = {layer["id"]: layer["shapes"] for layer in meta["layers"] if "shapes" in layer}
    path, worst, frames = DIST / meta["files"]["glb"], (0.0, ""), 0
    shares, clips = files.glb_shares(path), files.glb_clips(path)
    for clip, (rotations, _) in clips.items():
        asked = {}
        for form in meta["shapes"]:
            q = rotations[:, [named.index(joint) for joint in form["joints"]]]
            own = {key: np.array(form[key]) for key in ("poses", "scale", "offset", "factors")}
            far = (1 - np.einsum("fji,rji->frj", q, own["poses"]) ** 2) @ own["scale"]
            taken = np.sqrt(far + form["width"] ** 2) @ own["factors"] + own["offset"]
            asked |= dict(zip(form["names"], taken.T))
        frames += len(rotations)
        for part, names in parts.items():
            off = np.abs(shares[clip][part] - np.stack([asked[name] for name in names], axis=1)).max(0)
            worst = max(worst, (float(off.max()), f"{names[int(off.argmax())]} in {clip}"))
    return worst[0] <= STEP, f"{frames} frames of {len(parts)} parts, at most {worst[0]:.4f} of a shape off: {worst[1]}"


def _region(m, meshes, names):
    """(the layer and points of each of these structures' right sides, the faces of each, numbered through)."""
    own, F, count = [], [], 0
    for name in names:
        instance = next(i for i in m.instances if i.structure.id == name and i.side != "l")
        layer = m.layers[instance.structure.layer]
        own.append((layer, np.flatnonzero(layer.cell == instance.cell)))
        F.append(meshes[name][0][2].astype(np.int64) + count)
        count += len(own[-1][1])
    return own, F


def check_tissue(m):
    """The model `m` in the poses the tissue is kept in, those kept back from the fit too: how far its muscles are off
    it, and the volume of each."""
    meshes = lattice.load_meshes()
    fitted = forms.load(m.skeleton, meshes, lambda *_: None)
    if fitted.changed:
        return False, f"changed since they were worked out, run `pipeline tissue`: {', '.join(fitted.changed)}"
    problems, told = [], []
    for region, (names, turns, places) in forms.proofs().items():
        own, F = _region(m, meshes, names)
        X, whole = np.concatenate([layer.V[mine] for layer, mine in own]).astype(np.float64), np.concatenate(F)
        area = np.bincount(whole.ravel(), np.repeat(meshops.face_areas(X, whole) / 3, 3), len(X))
        rest = np.array([meshops.volume(X, f) for f in F])
        worst, volume = {True: (0, 0, ""), False: (0, 0, "")}, (0.0, "")
        for angles, held, Y in places:
            matrices, at = pose.matrices(m.skeleton, forms.spec_of(turns, angles)), " ".join(f"{a:g}" for a in angles)
            P = np.concatenate([pose.skinned(layer, matrices, mine) for layer, mine in own])
            worst[held] = max(worst[held], (*forms.between(Y, P, F, area), at))
            change = np.array([meshops.volume(P, f) for f in F]) / rest - 1
            k = int(np.abs(change).argmax())
            volume = max(volume, (abs(float(change[k])), f"{names[k]} at {at}"))
        for held, (most, largest, at) in worst.items():
            if most > forms.MEANT or largest > forms.LARGEST:
                kind = " kept back" if held else ""
                problems.append(f"{region}{kind}: {most * 1e3:.2f}/{largest * 1e3:.1f} mm at {at}")
        if volume[0] > VOLUME:
            problems.append(f"{region}: volume {volume[0] * 100:.1f} % off, {volume[1]}")
        most, largest = (max(w[k] for w in worst.values()) * 1e3 for k in (0, 1))
        told.append(f"{region}: {len(places)} poses, 95 % within {most:.2f} mm, all within {largest:.1f} mm, volumes "
                    f"within {volume[0] * 100:.1f} %")  # fmt: skip
    return not problems, "; ".join(problems + told) or "no tissue is kept for this body"
