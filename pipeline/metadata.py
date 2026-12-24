"""Machine-readable description of the model: structures, groups, joints, clips, poses."""

import functools
import hashlib
import json
import re

import jsonschema
import numpy as np

from . import (
    anchors,
    bp3d,
    catalog,
    export_glb,
    export_usd,
    limits,
    masses,
    model,
    older,
    pack,
    placing,
    pose,
    props,
    stretch,
    tables,
)
from .paths import BODY, CARRIED, RIG, ROOT, lite_files

SIDE = {"r": "right", "l": "left", "m": "midline"}
ROLES = ("drives", "assists", "holds")  # the roles `use` gives; `stretched` comes from the pose


@functools.cache
def _concepts():
    """{concept name: FMA ID} of BodyParts3D: of release 4.0, and of 3.0 for what 4.0 lacks."""
    known = {name: fma for concepts in bp3d.concepts().values() for fma, name in concepts}
    return {name: fma for fma, name in older.names().items()} | known


def _fma(structure, side):
    """FMA concept IDs of the BodyParts3D parts behind one instance of a structure."""
    ids = set()
    for part in structure.parts:
        name = re.sub(r"\bright\b", "left", part.name) if side == "l" else part.name
        ids.add(_concepts().get(name) or _concepts()[part.name])
    return sorted(ids, key=lambda s: int(s[3:]))


def face_files(name):
    """The files of what makes the face beneath the skin (pack.py)."""
    return {"glb": f"{name}.face.glb", "glbMeshopt": f"{name}.face.meshopt.glb", "usdz": f"{name}.face.usdz"}


def cover_files(name):
    """The files of the skin with its hair and the fat beneath it (cover.py)."""
    return {"glb": f"{name}.cover.glb", "glbMeshopt": f"{name}.cover.meshopt.glb", "usdz": f"{name}.cover.usdz"}


def complete_files(name):
    """The files with all of it: the figure, its face and what covers both."""
    return {"glb": f"{name}.complete.glb", "usdz": f"{name}.complete.usdz"}


def clip_files(name, clip):
    """A clip's USDZ and its compact file (compact.py), in a flat folder: `clip` in the name keeps a clip from meeting
    another file of the release."""
    return {"usdz": f"{name}.clip.{clip}.usdz", "data": f"{name}.clip.{clip}.json.deflate"}


def skeleton_key(data):
    """The compatibility key of a metadata dict (docs/INTEGRATION.md, Versions): the SHA-256 of the canonical JSON of
    [joints as [name, path, parent, position], structure ids sorted, anchors]. A consumer computes it the same way
    from the file; it takes in what baked motion and an app's own muscle lists depend on, and nothing else."""
    joints = [[j["name"], j["path"], j.get("parent"), j["position"]] for j in data["joints"]]
    ids = sorted(s["id"] for s in data["structures"])
    value = [joints, ids, data.get("anchors")]
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _lite_variant(info, lite):
    return {
        "files": lite_files(info["name"]),
        "layers": [
            {
                "id": name,
                "index": i,
                "usdPrim": f"/Figure/Rig/{export_glb.LAYER_PRIM.get(name, name.capitalize())}",
                "triangles": len(layer.F),
            }
            for i, (name, layer) in enumerate(lite.layers.items())
        ],
        "modes": ["normal"],
        "doubleSided": True,
    }


def _named(instances, name, groups):
    """Ids of the instances a name of rig/usage.yaml stands for: an id, a structure, a group, or one with _r or _l."""
    for side in (None, "r", "l"):
        if side and not name.endswith(f"_{side}"):
            continue
        base = name[:-2] if side else name
        group = groups.get(base, {})
        found = [i for i in instances if i.id == base] or [i for i in instances if i.structure.id == base]
        found = found or [i for i in instances if i.structure.group == base or i.structure.id in group.get("also", ())]
        found = [i for i in found if side in (None, i.side)]
        if found:
            return found
    raise ValueError(f"rig/usage.yaml: {name!r} is no structure or group")


def usage(instances, motion, path=RIG / "usage.yaml"):
    """`use` of the poses and clips rig/usage.yaml lists: ({pose: use}, {clip: use}).

    use: {role: {structure id: intensity}} in the roles drives, assists, holds, ids in catalog order. An intensity
    the file does not give comes from the role (`derived`), scaled so that drives sits at the entry's `bound`.
    """
    spec = tables.read(path)
    groups = {g["id"]: g for g in catalog.groups()}
    order = {i.id: n for n, i in enumerate(instances)}
    out = ({}, {})
    for kind, known, into in (("poses", set(motion.public), out[0]), ("clips", set(motion.clips), out[1])):
        for name, entry in (spec.get(kind) or {}).items():
            if name not in known:
                raise ValueError(f"rig/usage.yaml: {kind} {name!r} is not a shipped {kind[:-1]}")
            unknown = set(entry) - {*ROLES, "sources", "confidence", "bound"}
            if unknown:
                raise ValueError(f"rig/usage.yaml: {name}: unknown keys {sorted(unknown)}")
            scale = entry.get("bound", spec["derived"]["drives"]) / spec["derived"]["drives"]
            use, seen = {}, set()
            for role in ROLES:
                given = entry.get(role) or {}
                given = given if isinstance(given, dict) else dict.fromkeys(given)
                found = {}
                for key, value in given.items():
                    intensity = spec["derived"][role] * scale if value is None else value
                    if not 0 <= intensity <= 1:
                        raise ValueError(f"rig/usage.yaml: {name}: intensity {intensity} of {key} is not within 0-1")
                    for inst in _named(instances, key, groups):
                        if inst.structure.layer not in ("muscles", "shell"):  # shell: the lighter model's hands
                            raise ValueError(f"rig/usage.yaml: {name}: {inst.id} ({key}) is not a muscle")
                        if inst.id in seen:
                            raise ValueError(f"rig/usage.yaml: {name}: {inst.id} ({key}) has two roles or entries")
                        seen.add(inst.id)
                        found[inst.id] = round(float(intensity), 2)
                if found:
                    use[role] = dict(sorted(found.items(), key=lambda item: order[item[0]]))
            into[name] = use
    return out


def baked_pose(m, motion, name):
    """A pose in the form of the metadata: the rotation of every joint that leaves the rest pose, the root translation
    where its holds or the floor put it, and its setup and hold."""
    sk = m.skeleton
    q, root = placing.place_pose(m, motion, name)
    setup, hold = anchors.pose_hold(motion, name)
    return {
        "rootTranslation": pose.rounded(root),
        "rotations": {sk.names[j]: pose.rounded(q[j]) for j in range(len(sk.names)) if abs(q[j][3]) < 1 - 1e-9},
        **({"setup": setup} if setup else {}),
        **({"hold": hold} if hold else {}),
    }


def _layers(m):
    """The entries of the parts of a file, in their order: a layer, or what is shown with one (catalog.SHOWN_WITH)."""
    found = []
    for index, (name, layer) in enumerate(m.layers.items()):
        shown_with = catalog.SHOWN_WITH.get(name)
        ranges = catalog.CELL_RANGES.get(name) or [(int(layer.cell.min()), int(layer.cell.max()) + 1)]
        (first, last), *more = ranges
        found.append({
            "id": name,
            "index": index,
            "usdPrim": f"/Figure/Rig/{export_glb.LAYER_PRIM[name]}",
            "defaultColor": list(model.LAYER_COLOR[name if name in model.LAYER_COLOR else shown_with]),
            "cells": [first, last - 1],
            **({"moreCells": [[lo, hi - 1] for lo, hi in more]} if more else {}),
            **({"with": shown_with} if shown_with else {}),
            **({"doubleSided": True} if name in export_glb.BOTH_SIDES else {}),
            "triangles": len(layer.F),
        })  # fmt: skip
    return found


def build(m, clips, starts, info, motion, attachments=None, lite=None, patches=(), release=None):
    """The metadata; `attachments` are the paths of stretch.describe, by structure id.

    `lite` (a model.Model with one layer, `body`) adds `variants.lite` and `variants` on the structures;
    `patches` (dicts with cell, covering, deep and variants) adds `patches`; `release` (build.Release) says what lies in
    which file (pack.py): it adds `face`, `cover` and `complete`, the cover's structures and the smooth head, `part` of
    the structures in the face's file and `coveredBy` of those the fat hides (cover.coverage). Without these, the output
    is that of the model `m` alone.
    """
    sk = m.skeleton
    attachments = attachments or {}
    groups = catalog.groups()
    known_groups = {g["id"] for g in groups}
    structures = []
    cover = release.cover if release else None
    smooth = [i for i in release.head.instances if i.structure.layer == "shell"] if release else []
    own = m.instances + smooth + (cover.instances if cover else [])
    apart = {i.id: pack.FACE + i.structure.layer for i in pack.of_face(m.instances)} if release else {}
    full_ids = {i.id for i in own}
    lite_instances = lite.instances if lite else []
    lite_triangles = {i.id: i.triangles for i in lite_instances}
    instances = own + [i for i in lite_instances if i.id not in full_ids]  # hands and feet: the lighter model's
    surfaces = catalog.surfaces(list({i.structure.id: i.structure for i in instances}.values()))
    for inst in instances:
        s = inst.structure
        if s.group not in known_groups:
            raise ValueError(f"{s.id}: group {s.group!r} is not in groups.yaml")
        entry = {
            "id": inst.id,
            "base": s.id,
            "cell": inst.cell,
            "layer": s.layer,
            **({"part": apart[inst.id]} if inst.id in apart else {}),
            "side": SIDE[inst.side],
            "group": s.group,
            "names": s.names,
            **({"defaultColor": list(s.color)} if s.color else {}),
            **({"shadeMin": list(s.shade)} if s.shade else {}),
            **({"fades": {"into": s.fades[0], "from": s.fades[1]}} if s.fades else {}),
            "origin": "generated" if not s.parts else ("mixed" if s.generate else "bodyparts3d"),
            "fma": _fma(s, inst.side),
            "triangles": inst.triangles,
        }
        if s.paired:
            entry["mirror"] = f"{s.id}_{'l' if inst.side == 'r' else 'r'}"
        if lite:
            has = (("full", inst.id in full_ids), ("lite", lite_triangles.get(inst.id, 0) > 0))
            entry["variants"] = [variant for variant, present in has if present]
        if surfaces[inst.id]:
            entry["surface"] = [cover for cover, _ in surfaces[inst.id]]
        if inst.id in attachments:
            entry["attachments"] = attachments[inst.id]
        if cover and inst.id in cover.covered:
            entry["coveredBy"] = cover.covered[inst.id]
        structures.append(entry)
    paths = export_usd.joint_paths(sk)
    ranges = limits.load(sk)
    eased = {
        helper: {"of": sk.names[joint], "share": round(step / (len(between) + 1), 6)}
        for joint, between in sk.eases.items()
        for step, helper in enumerate(between, start=1)
    }
    pose_use, clip_use = usage(instances, motion)
    poses = {
        name: {**baked_pose(m, motion, name), **({"use": pose_use[name]} if name in pose_use else {})}
        for name in motion.public
    }
    width = catalog.PALETTE_CELLS * model.CELL_PX
    data = {
        "name": info["name"],
        **({"body": BODY} if CARRIED else {}),
        "version": info["version"],
        "license": info["license"],
        "copyright": info["copyright"],
        "attribution": info["attribution"],
        "units": "metres",
        "axes": {"up": "+Y", "front": "+Z", "left": "+X"},
        "files": info["files"],
        "palette": {
            "cells": catalog.PALETTE_CELLS,
            "cellPixels": model.CELL_PX,
            "rows": model.PALETTE_ROWS,
            "width": width,
            "height": model.PALETTE_ROWS,
            "shadeMin": model.SHADE_MIN,
            "isolateShadeMin": model.ISOLATE_SHADE_MIN,
            "uv": "glTF: u = (cell + 0.5) / cells, v = (0.5 + shade * (rows - 1)) / rows; USD: v flipped (1 - v)",
        },
        "layers": _layers(release.figure if release else m),
        "structures": structures,
        "groups": [
            {
                "id": g["id"],
                "names": g["names"],
                "region": g["region"],
                "structures": [s["id"] for s in structures if s["group"] == g["id"]]
                + [s["id"] for base in g.get("also", ()) for s in structures if s["base"] == base],
                "aliases": g.get("aliases") or {},
            }
            for g in groups
            if any(s["group"] == g["id"] for s in structures)
        ],
        "joints": [
            {
                "name": name,
                "path": paths[j],
                "parent": sk.names[sk.parents[j]] if sk.parents[j] >= 0 else None,
                "position": pose.rounded(sk.positions[j]),
                "mirror": sk.names[sk.mirror[j]],
                "dof": {rotation: pose.rounded(axis) for rotation, axis in sk.axes[name].items()},
                **({"limits": ranges[name]} if name in ranges else {}),
                **({"ease": eased[j]} if j in eased else {}),
                **({"keeps": sk.names[sk.keeps[j]]} if j in sk.keeps else {}),
                **({"driven": True} if name in sk.driven else {}),
            }
            for j, name in enumerate(sk.names)
        ],
        "chains": sk.chains,
        "drivers": sk.config.get("drivers", {}),
        **limits.described(sk),
        "clips": [
            {
                "name": clip["name"],
                "duration": round(float(clip["times"][-1]), 6),
                "fps": pose.FPS,
                "frames": len(clip["times"]),
                "loop": bool(clip["loop"]),
                "usdStart": round(start / export_usd.FPS, 6),
                "usdEnd": round((start + len(clip["times"]) - 1) / export_usd.FPS, 6),
                "usdFile": clip_files(info["name"], clip["name"])["usdz"],
                "dataFile": clip_files(info["name"], clip["name"])["data"],
                **({"setup": clip["setup"]} if clip.get("setup") else {}),
                **({"holds": clip["holds"]} if clip.get("holds") else {}),
                **({"use": clip_use[clip["name"]]} if clip["name"] in clip_use else {}),
            }
            for clip, start in zip(clips, starts)
        ],
        "poses": poses,
        "setups": {
            name: {"files": props.files(name), "props": [prop.describe() for prop in setup.values()]}
            for name, setup in motion.setups.items()
        },
        "finishes": props.finishes(),
        "anchors": anchors.describe(sk, motion.anchors),
        "masses": masses.describe(sk),
        "stretch": {"threshold": stretch.STRETCHED, "full": stretch.FULL},
    }
    data["compatibility"] = {"skeletonSha256": skeleton_key(data)}
    if lite:
        data["variants"] = {"lite": _lite_variant(info, lite)}
    if release:
        name, over = info["name"], _layers(release.over)
        for layer in over:
            if layer["id"] == "head_skin":
                layer["replaces"] = [i.id for i in cover.instances if i.structure.id in catalog.of_a_face()]
        data["face"] = {"files": face_files(name), "layers": _layers(release.face), "replaces": [i.id for i in smooth]}
        data["cover"] = {
            "files": cover_files(name),
            "layers": over,
            "morphs": [_morph(morph, sk.names) for morph in cover.morphs],
        }
        data["complete"] = {"files": complete_files(name), "layers": list(release.complete.layers)}
    if patches:
        keys = ("cell", "covering", "deep", "variants")
        data["patches"] = [{k: p[k] for k in keys} for p in patches]
    return data


def _morph(morph, joints):
    joint, other, row, column = morph.rule
    return {"name": morph.name, "joint": joints[joint], "against": joints[other], "row": row, "column": column}


def validate(data):
    schema = json.load(open(ROOT / "schema" / "metadata.schema.json", encoding="utf-8"))
    jsonschema.validate(data, schema)
    cells = [s["cell"] for s in data["structures"]]
    if len(cells) != len(set(cells)):
        raise ValueError("two structures share a palette cell")
    ids = {s["id"] for s in data["structures"]}
    for s in data["structures"]:
        if "mirror" in s and s["mirror"] not in ids:
            raise ValueError(f"{s['id']}: mirror {s['mirror']} does not exist")
    for name, entry in [*data["poses"].items(), *((c["name"], c) for c in data["clips"])]:
        named = [sid for role in entry.get("use", {}).values() for sid in role]
        if not set(named) <= ids or len(named) != len(set(named)):
            raise ValueError(f"{name}: `use` names unknown structures or one twice")
    _validate_variants(data, ids)
    face, cover = (data.get(key, {"layers": ()}) for key in ("face", "cover"))
    for part in (face, *cover["layers"]):
        if unknown := set(part.get("replaces", ())) - ids:
            raise ValueError(f"`replaces`: {sorted(unknown)} are not structures")
    if unknown := {s["part"] for s in data["structures"] if "part" in s} - {layer["id"] for layer in face["layers"]}:
        raise ValueError(f"`part`: {sorted(unknown)} are no parts of the face's file")
    joints = {j["name"] for j in data["joints"]}
    for morph in data.get("cover", {}).get("morphs", ()):
        if not {morph["joint"], morph["against"]} <= joints:
            raise ValueError(f"cover: the morph {morph['name']} names joints that are not there")
    if data["compatibility"]["skeletonSha256"] != skeleton_key(data):
        raise ValueError("compatibility.skeletonSha256 is not the key of the joints, structures and anchors")


def _validate_variants(data, ids):
    """The lighter model and the patches: every variant is declared, every patch stands where it can be painted."""
    declared = {"full", *data.get("variants", {})}
    by_id = {s["id"]: s for s in data["structures"]}
    layers = [*data["layers"], *data.get("cover", {}).get("layers", ())]
    ranges = {layer["id"]: [layer["cells"], *layer.get("moreCells", ())] for layer in layers}
    used = {s["cell"] for s in data["structures"]}
    for s in data["structures"]:
        if not set(s.get("variants", ())) <= declared:
            raise ValueError(f"{s['id']}: variants {s['variants']} are not all declared in `variants`")
    for p in data.get("patches", ()):
        if p["cell"] in used:
            raise ValueError(f"patch cell {p['cell']} is already used")
        used.add(p["cell"])
        if not set(p["variants"]) <= declared:
            raise ValueError(f"patch {p['cell']}: variants {p['variants']} are not all declared in `variants`")
        missing = [i for i in (p["covering"], *p["deep"]) if i not in ids]
        if missing:
            raise ValueError(f"patch {p['cell']}: {missing} are not structures")
        cover = by_id[p["covering"]]
        if not any(lo <= p["cell"] <= hi for lo, hi in ranges[cover["layer"]]):
            raise ValueError(f"patch {p['cell']}: outside the {cover['layer']} cells of {cover['id']}")
        if not set(p["variants"]) <= set(cover.get("variants", declared)):
            raise ValueError(f"patch {p['cell']}: {cover['id']} has no surface on {p['variants']}")


def write(path, data):
    validate(data)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.write("\n")


def default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))
