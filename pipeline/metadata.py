"""Machine-readable description of the model: structures, groups, joints, clips, poses."""

import json
import re

import jsonschema
import numpy as np

from . import anchors, bp3d, catalog, export_glb, export_usd, limits, model, pose, props, stretch
from .paths import ROOT

SIDE = {"r": "right", "l": "left", "m": "midline"}


def _fma(structure, side):
    """FMA concept IDs of the BodyParts3D parts behind one instance of a structure."""
    ids = []
    name_to_fma = {name: fma for concepts in bp3d.concepts().values() for fma, name in concepts}
    for part in structure.parts:
        name = part.name
        if side == "l":
            name = re.sub(r"\bright\b", "left", name)
        ids.append(name_to_fma.get(name) or bp3d.fma_id(part.element, part.name))
    return sorted(set(ids), key=lambda s: int(s[3:]))


def _round(values, digits=6):
    return [round(float(v), digits) for v in values]


def build(m, clips, starts, info, motion, attachments=None):
    """The metadata; `attachments` are the paths of stretch.describe, by structure id."""
    sk = m.skeleton
    attachments = attachments or {}
    groups = catalog.groups()
    known_groups = {g["id"] for g in groups}
    structures = []
    surfaces = catalog.surfaces(list({i.structure.id: i.structure for i in m.instances}.values()))
    for inst in m.instances:
        s = inst.structure
        if s.group not in known_groups:
            raise ValueError(f"{s.id}: group {s.group!r} is not in groups.yaml")
        entry = {
            "id": inst.id,
            "base": s.id,
            "cell": inst.cell,
            "layer": s.layer,
            "side": SIDE[inst.side],
            "group": s.group,
            "names": s.names,
            "origin": "generated" if not s.parts else ("mixed" if s.generate else "bodyparts3d"),
            "fma": _fma(s, inst.side),
            "triangles": inst.triangles,
        }
        if s.paired:
            entry["mirror"] = f"{s.id}_{'l' if inst.side == 'r' else 'r'}"
        if surfaces[inst.id]:
            entry["surface"] = [cover for cover, _ in surfaces[inst.id]]
        if inst.id in attachments:
            entry["attachments"] = attachments[inst.id]
        structures.append(entry)
    paths = export_usd.joint_paths(sk)
    ranges = limits.load(sk)
    eased = {
        helper: {"of": sk.names[joint], "share": round(step / (len(between) + 1), 6)}
        for joint, between in sk.eases.items()
        for step, helper in enumerate(between, start=1)
    }
    poses = {}
    for name in motion.public:
        q, _ = motion.local(name)
        moved = {sk.names[j]: _round(q[j]) for j in range(len(sk.names)) if abs(q[j][3]) < 1 - 1e-9}
        setup, hold = anchors.pose_hold(motion, name)
        poses[name] = {
            "rootTranslation": _round(anchors.place_pose(m, motion, name)),
            "rotations": moved,
            **({"setup": setup} if setup else {}),
            **({"hold": hold} if hold else {}),
        }
    width = catalog.PALETTE_CELLS * model.CELL_PX
    return {
        "name": info["name"],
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
        "layers": [
            {
                "id": name,
                "index": i,
                "usdPrim": f"/Figure/Rig/{export_glb.LAYER_PRIM[name]}",
                "defaultColor": list(model.LAYER_COLOR[name]),
                "cells": [catalog.CELL_RANGES[name][0], catalog.CELL_RANGES[name][1] - 1],
                "triangles": len(layer.F),
            }
            for i, (name, layer) in enumerate(m.layers.items())
        ],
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
                "position": _round(sk.positions[j]),
                "mirror": sk.names[sk.mirror[j]],
                "dof": {rotation: _round(axis) for rotation, axis in sk.axes[name].items()},
                **({"limits": ranges[name]} if name in ranges else {}),
                **({"ease": eased[j]} if j in eased else {}),
            }
            for j, name in enumerate(sk.names)
        ],
        "chains": sk.chains,
        "drivers": sk.config.get("drivers", {}),
        "clips": [
            {
                "name": clip["name"],
                "duration": round(float(clip["times"][-1]), 6),
                "fps": pose.FPS,
                "frames": len(clip["times"]),
                "loop": bool(clip["loop"]),
                "usdStart": round(start / export_usd.FPS, 6),
                "usdEnd": round((start + len(clip["times"]) - 1) / export_usd.FPS, 6),
                "usdFile": f"clips/{clip['name']}.usdz",
                **({"setup": clip["setup"]} if clip.get("setup") else {}),
                **({"holds": clip["holds"]} if clip.get("holds") else {}),
            }
            for clip, start in zip(clips, starts)
        ],
        "poses": poses,
        "setups": {
            name: {"files": props.files(name), "props": [prop.describe() for prop in setup.values()]}
            for name, setup in motion.setups.items()
        },
        "anchors": anchors.describe(sk, motion.anchors),
        "stretch": {"threshold": stretch.STRETCHED},
    }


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


def write(path, data):
    validate(data)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.write("\n")


def default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))
