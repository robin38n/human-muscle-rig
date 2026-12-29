import functools
import hashlib
import json
import re

from . import (
    anchors,
    bp3d,
    catalog,
    export_glb,
    limits,
    masses,
    model,
    older,
    pack,
    placing,
    pose,
    props,
    pulls,
    schemas,
    stretch,
    tables,
    work,
)
from .paths import BODY, CARRIED, RIG, ROOT, complete_files, face_files, lite_files

SIDE = {"r": "right", "l": "left", "m": "midline"}
ROLES = ("drives", "assists", "holds")


@functools.cache
def _concepts():
    known = {name: fma for concepts in bp3d.concepts().values() for fma, name in concepts}
    return {name: fma for fma, name in older.names().items()} | known


def _fma(structure, side):
    ids = set()
    for part in structure.parts:
        name = re.sub(r"\bright\b", "left", part.name) if side == "l" else part.name
        ids.add(_concepts().get(name) or _concepts()[part.name])
    return sorted(ids, key=lambda s: int(s[3:]))


def clip_files(name, clip):
    return {"usdz": f"{name}.clip.{clip}.usdz", "data": f"{name}.clip.{clip}.json.deflate"}


def skeleton_key(data):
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
                "usdPrim": f"/Figure/Rig/{export_glb.prim(name)}",
                "triangles": len(layer.F),
            }
            for i, (name, layer) in enumerate(lite.layers.items())
        ],
        "modes": ["normal"],
        "doubleSided": True,
    }


def _named(instances, name, groups):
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
                        if inst.structure.layer not in ("muscles", "shell"):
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
    found = []
    for index, (name, layer) in enumerate(m.layers.items()):
        shown_with = pack.layer_of(name)
        ranges = catalog.CELL_RANGES.get(name) or [(int(layer.cell.min()), int(layer.cell.max()) + 1)]
        (first, last), *more = ranges
        found.append({
            "id": name,
            "index": index,
            "usdPrim": f"/Figure/Rig/{export_glb.prim(name)}",
            "defaultColor": list(model.LAYER_COLOR[name if name in model.LAYER_COLOR else shown_with]),
            "cells": [first, last - 1],
            **({"moreCells": [[lo, hi - 1] for lo, hi in more]} if more else {}),
            **({"with": shown_with} if shown_with else {}),
            **({"shapes": layer.drive.names} if layer.shapes is not None else {}),
            "triangles": len(layer.F),
        })  # fmt: skip
    return found


def _shapes(shapes):
    """What an app needs to tell how much of each shape a pose takes (forms.py)."""
    return [
        {
            "id": form.id,
            "names": form.names,
            "joints": form.joints,
            "width": form.width.tolist(),
            # Neighbouring poses can have large factors of opposite sign. Rounding their rotations spoils the sum.
            "scale": form.scale.tolist(),
            "poses": form.poses.tolist(),
            "offset": form.offset.tolist(),
            "factors": form.factors.tolist(),
        }
        for form in shapes.forms
    ]


def build(m, clips, starts, info, motion, attachments=None, lite=None, patches=(), release=None):
    sk = m.skeleton
    attachments = attachments or {}
    groups = catalog.groups()
    known_groups = {g["id"] for g in groups}
    structures = []
    smooth = release.head.instances if release else []
    own = m.instances + smooth
    apart = {i.id: pack.FACE + i.structure.layer for i in pack.of_face(m.instances)} if release else {}
    for name, layer in release.figure.layers.items() if release else ():
        if pack.layer_of(name):  # a limb's part of a layer
            cells = set(layer.cell.tolist())
            apart |= {i.id: name for i in m.instances if i.cell in cells}
    full_ids = {i.id for i in own}
    lite_instances = lite.instances if lite else []
    lite_triangles = {i.id: i.triangles for i in lite_instances}
    instances = own + [i for i in lite_instances if i.id not in full_ids]
    surfaces = catalog.surfaces([i.structure for i in instances])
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
        structures.append(entry)
    paths = sk.paths()
    ranges = limits.load(sk)
    eased = {helper: {"of": sk.names[share.of], "share": round(share.part, 6)} for helper, share in sk.shares.items()}
    pose_use, clip_use = usage(instances, motion)
    poses = {
        name: {**baked_pose(m, motion, name), **({"use": pose_use[name]} if name in pose_use else {})}
        for name in motion.public
    }
    width = catalog.PALETTE_CELLS * model.CELL_PX
    figure = release.figure if release else m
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
        "layers": _layers(figure),
        **({"shapes": _shapes(shapes)} if (shapes := model.shapes_of(pack.scaled(figure))) else {}),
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
                "usdStart": round(start / pose.FPS, 6),
                "usdEnd": round((start + len(clip["times"]) - 1) / pose.FPS, 6),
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
        "muscles": pulls.describe(sk),
        "work": work.describe(work.Figure(m)),
    }
    data["compatibility"] = {"skeletonSha256": skeleton_key(data)}
    if lite:
        data["variants"] = {"lite": _lite_variant(info, lite)}
    if release:
        name = info["name"]
        data["face"] = {"files": face_files(name), "layers": _layers(release.face), "replaces": [i.id for i in smooth]}
        data["complete"] = {"files": complete_files(name), "layers": list(release.complete.layers)}
    if patches:
        keys = ("cell", "covering", "deep", "variants")
        data["patches"] = [{k: p[k] for k in keys} for p in patches]
    return data


def validate(data):
    schema = json.load(open(ROOT / "schema" / "metadata.schema.json", encoding="utf-8"))
    if error := schemas.first_error(schemas.Validator(schema), data):
        raise error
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
    face = data.get("face", {"layers": ()})
    if unknown := set(face.get("replaces", ())) - ids:
        raise ValueError(f"`replaces`: {sorted(unknown)} are not structures")
    parts = {layer["id"] for layer in (*data["layers"], *face["layers"]) if "with" in layer}
    if unknown := {s["part"] for s in data["structures"] if "part" in s} - parts:
        raise ValueError(f"`part`: {sorted(unknown)} are no parts of the figure's or the face's file")
    if {k for layer in data["layers"] for k in layer.get("shapes", ())} != {
        k for form in data.get("shapes", ()) for k in form["names"]
    }:
        raise ValueError("`shapes`: the parts do not have the shapes that are described")
    if data["compatibility"]["skeletonSha256"] != skeleton_key(data):
        raise ValueError("compatibility.skeletonSha256 is not the key of the joints, structures and anchors")


def _validate_variants(data, ids):
    declared = {"full", *data.get("variants", {})}
    by_id = {s["id"]: s for s in data["structures"]}
    ranges = {layer["id"]: [layer["cells"], *layer.get("moreCells", ())] for layer in data["layers"]}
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
