import numpy as np

from .. import forms, lattice, meshops, pose
from ..paths import DIST
from ..tissue import anatomy
from . import files

STEP = 0.006


def check_shapes_in_step():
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
            own = {key: np.array(form[key]) for key in ("poses", "scale", "width", "offset", "factors")}
            far = (1 - np.einsum("fji,rji->frj", q, own["poses"]) ** 2) @ own["scale"].T + own["width"] ** 2
            taken = np.sqrt(np.maximum(far, 0)).sum(-1) @ own["factors"] + own["offset"]
            asked |= dict(zip(form["names"], taken.T))
        frames += len(rotations)
        for part, names in parts.items():
            off = np.abs(shares[clip][part] - np.stack([asked[name] for name in names], axis=1)).max(0)
            worst = max(worst, (float(off.max()), f"{names[int(off.argmax())]} in {clip}"))
    return worst[0] <= STEP, f"{frames} frames of {len(parts)} parts, at most {worst[0]:.4f} of a shape off: {worst[1]}"


def _region(m, meshes, names):
    own, F, count = [], [], 0
    for name in names:
        instance = next(i for i in m.instances if i.structure.id == name and i.side != "l")
        layer = m.layers[instance.structure.layer]
        mine = layer.cell == instance.cell
        points = np.flatnonzero(mine)
        own.append((layer, points))
        _, V, faces = meshes[name][0]
        if len(points) != len(V):
            active = layer.F[mine[layer.F[:, 0]]]
            if not mine[active].all():
                raise ValueError(f"{name}: face spans more than one structure")
            faces = (np.cumsum(mine) - 1)[active]
        F.append(faces.astype(np.int64) + count)
        count += len(points)
    return own, F


def _coverage(region, spec, names, turns, places):
    problems = []
    if names != spec["soft"]:
        problems.append(f"{region}: different muscles from rig/tissue.yaml")
    if turns != spec["turns"]:
        problems.append(f"{region}: different turns from rig/tissue.yaml")
    given = [(tuple(angles), held) for angles, held, _ in places]
    if len(set(given)) != len(given):
        problems.append(f"{region}: repeated poses")
    for held, kinds in ((False, ("pilot", "fit", "more")), (True, ("held", "moves"))):
        expected = {tuple(a) for kind in kinds for a in spec.get(kind, ()) if any(a)}
        found = {angles for angles, kept in given if kept == held}
        label = "kept back" if held else "fitted"
        for reason, poses in (("missing", expected - found), ("unexpected", found - expected)):
            if poses:
                problems.append(f"{region}: {len(poses)} {reason} {label} poses, first {min(poses)}")
    return problems


def check_tissue(m):
    meshes = lattice.load_meshes()
    fitted = forms.load(m.skeleton, meshes, lambda *_: None)
    if fitted.changed:
        return False, f"changed since they were worked out, run `pipeline tissue`: {', '.join(fitted.changed)}"
    problems, told = [], []
    proofs = forms.proofs()
    if forms.path().exists():
        for region, spec in anatomy.table()["regions"].items():
            if region not in proofs:
                problems.append(f"{region}: no reference surfaces")
            else:
                problems.extend(_coverage(region, spec, *proofs[region]))
    for region, (names, turns, places) in proofs.items():
        own, F = _region(m, meshes, names)
        X, whole = np.concatenate([layer.V[mine] for layer, mine in own]).astype(np.float64), np.concatenate(F)
        area = np.bincount(whole.ravel(), np.repeat(meshops.face_areas(X, whole) / 3, 3), len(X))
        rest = np.array([meshops.volume(X, f) for f in F])
        worst, volume = {held: [(0.0, ""), (0.0, "")] for held in (False, True)}, (0.0, "")
        for angles, held, Y in places:
            matrices, at = pose.matrices(m.skeleton, forms.spec_of(turns, angles)), " ".join(f"{a:g}" for a in angles)
            P = np.concatenate([pose.skinned(layer, matrices, mine) for layer, mine in own])
            for name, errors in zip(names, forms.by_structure(Y, P, F, area)):
                for k, distance in enumerate(errors):
                    worst[held][k] = max(worst[held][k], (distance, f"{name} at {at}"))
            change = np.array([meshops.volume(P, f) for f in F]) / rest - 1
            k = int(np.abs(change).argmax())
            volume = max(volume, (abs(float(change[k])), f"{names[k]} at {at}"))
        for held, ((most, where), (largest, at)) in worst.items():
            kind = " kept back" if held else ""
            if most > forms.MEANT:
                problems.append(f"{region}{kind}: 95 % within {most * 1e3:.2f} mm, {where}")
            if largest > forms.LARGEST:
                problems.append(f"{region}{kind}: at most {largest * 1e3:.2f} mm, {at}")
        if volume[0] > forms.VOLUME:
            problems.append(f"{region}: volume {volume[0] * 100:.1f} % off, {volume[1]}")
        most, largest = (max(w[k][0] for w in worst.values()) * 1e3 for k in (0, 1))
        told.append(f"{region}: {len(places)} poses, 95 % within {most:.2f} mm, all within {largest:.1f} mm, volumes "
                    f"within {volume[0] * 100:.1f} %")  # fmt: skip
    return not problems, "; ".join(problems + told) or "no tissue is kept for this body"
