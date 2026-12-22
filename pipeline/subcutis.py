"""The skin and the subcutaneous fat over the body by segment (rig/subcutis.yaml, ADR 44).

Every point under the skin belongs to a segment of the body by its nearest bone, a limb's only where the nearest
structure moves with that limb (the gluteal muscles, pectoral and latissimus move with the trunk). The trunk is divided
into front and back by the plane through shoulders and hips, its front into chest and abdomen at the lower end of the
sternum; its pelvis below the iliac crest, behind that plane or beside the anterior superior iliac spine, is buttocks
and hips. `targets` gives the thickness of both layers all over the skin: between points measured round trunk and
limbs, each segment brought to its own mean, and between places on head, hands and feet. The cover blends them along
the surface so two sides of a fold stay independent.
"""

import functools

import numpy as np
import yaml
from scipy import ndimage

from .paths import BODIES, BODY, RIG

PARTS = {"head": "skull", "hand": "hand_bones", "foot": "foot_bones"}  # segments given by places, that go with these
NEAREST = 0.003  # metres round a place within which its own values hold
SEGMENTS = ("head", "neck", "chest", "abdomen", "back", "buttocks", "upper_arm", "forearm", "hand", "thigh",
            "lower_leg", "foot")  # fmt: skip
BONES = {  # the segment of a point by its nearest bone; the trunk's bones give chest, abdomen, back or buttocks
    "head": ("skull", "mandible", "upper_teeth", "lower_teeth"),
    "neck": ("cervical_vertebrae", "hyoid_bone"),
    "upper_arm": ("humerus",),
    "forearm": ("radius", "ulna"),
    "hand": ("hand_bones",),
    "thigh": ("femur", "patella"),
    "lower_leg": ("tibia", "fibula"),
    "foot": ("foot_bones",),
}
TRUNK = ("chest", "abdomen", "back", "buttocks")
LIMBS = {"upper_arm": ("upper_arm", "forearm"), "forearm": ("forearm", "hand"), "thigh": ("thigh", "shin"),
         "lower_leg": ("shin", "foot")}  # the joints each runs between  # fmt: skip
ARM = BONES["upper_arm"] + BONES["forearm"] + BONES["hand"]
LEG = BONES["thigh"] + BONES["lower_leg"] + BONES["foot"]


@functools.cache
def load(body=BODY):
    """rig/subcutis.yaml; for another body than the male one its skin times the body's ratios (`subcutis` in
    rig/bodies/<body>.yaml) by segment."""
    spec = yaml.safe_load(open(RIG / "subcutis.yaml", encoding="utf-8"))
    spec["skin_ratio"] = {}
    if body != BODIES[0]:
        from . import shape

        spec["skin_ratio"] = shape.load(body)["subcutis"]["skin"]
        spec["skin"] = {name: value * spec["skin_ratio"].get(name, 1.0) for name, value in spec["skin"].items()}
    return spec


def depots():
    """[(structure id, [segment indices])] of the fat's structures, in the file's order."""
    return [(sid, [SEGMENTS.index(s) for s in segs]) for sid, segs in load()["depots"].items()]


def _extent(mask, axis):
    """Index range of a mask's voxels along an axis."""
    hit = np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != axis)))
    return hit[0], hit[-1]


def _nearest(where, values):
    """`values` at the nearest voxel of the mask `where`, for every voxel."""
    nearest = ndimage.distance_transform_edt(~where, return_distances=False, return_indices=True)
    return values[tuple(nearest)]


def segments(grid, part, parts, label, structure_limb, skeleton):
    """Index into SEGMENTS of every voxel of the lattice (right half), by its nearest bone and, in the trunk, by its
    place. A limb's bones count only where the nearest structure is its limb's (skin.Field.structure_limb): the
    thigh beside the hand is the thigh's, the hip over the gluteal muscles the trunk's."""
    assert list(skeleton.config["limbs"]) == ["upper_arm", "thigh"]  # structure_limb: 0 trunk, 1 arm, 2 leg
    sid = np.array([""] + [p[0] for p in parts])
    of_bone = np.full(len(sid), -1, np.int8)
    for name, bones in BONES.items():
        of_bone[np.isin(sid, bones)] = SEGMENTS.index(name)
    bone = _nearest(part > 0, part)
    limb = _nearest(label > 0, structure_limb[label])
    arm, leg = np.isin(sid, ARM), np.isin(sid, LEG)
    for number, barred in ((0, arm | leg), (1, leg), (2, arm)):
        wrong = (limb == number) & barred[bone]
        if wrong.any():
            bone[wrong] = _nearest((part > 0) & ~barred[part], part)[wrong]
    del limb
    out = of_bone[bone]
    ys = grid.centers(1)
    x = np.arange(part.shape[0]).reshape(-1, 1, 1)
    y, z = ys.reshape(1, -1, 1), grid.centers(2).reshape(1, 1, -1)
    shoulder, hip = (skeleton.positions[skeleton.index(n)] for n in ("upper_arm_r", "thigh_r"))
    t = np.clip((y - hip[1]) / (shoulder[1] - hip[1]), 0, 1)
    front = z > hip[2] + t * (shoulder[2] - hip[2])  # the plane through hips and shoulders
    hip_bone = np.isin(part, np.flatnonzero(sid == "hip_bone"))
    xiphoid = ys[_extent(np.isin(part, np.flatnonzero(sid == "sternum")), 1)[0]]
    crest = ys[_extent(hip_bone, 1)[1]]
    above = hip_bone[:, np.searchsorted(ys, hip[1]) :]  # the ilium, above the hip joint: its most forward point
    spine = np.argwhere(above[:, :, _extent(above, 2)[1]])[:, 0].mean()  # is the anterior superior iliac spine
    pelvis = np.isin(sid, ("hip_bone", "sacrum"))[bone]
    trunk = out < 0
    out[trunk & front & (y >= xiphoid)] = SEGMENTS.index("chest")
    out[trunk & front & (y < xiphoid)] = SEGMENTS.index("abdomen")
    out[trunk & ~front] = SEGMENTS.index("back")
    out[trunk & pelvis & (y < crest) & (~front | (x < spine))] = SEGMENTS.index("buttocks")
    return out


def _on_trunk(V, trunk, body):
    """Millimetres of fat by `trunk` of the file over points of the trunk: V all of the skin, `trunk` which of it."""
    spec = load(body)["trunk"]
    table = spec[body]
    levels = sorted(table)
    P = V[trunk]
    rows = np.round(P[:, 1] / 0.02).astype(int)
    keys = np.unique(rows)
    lo, hi, wide = (np.array([f(P[rows == k, a]) for k in keys])
                    for f, a in ((np.min, 2), (np.max, 2), (lambda x: np.abs(x).max(), 0)))  # fmt: skip
    lo, hi, wide = (np.interp(P[:, 1] / 0.02, keys, v) for v in (lo, hi, wide))
    round_ = np.degrees(np.arctan2(np.abs(P[:, 0]) / wide, (2 * P[:, 2] - lo - hi) / (hi - lo)))
    at = np.stack([np.interp(round_, spec["angle"], table[level]) for level in levels])
    height = np.interp((P[:, 1] - V[:, 1].min()) / np.ptp(V[:, 1]), levels, np.arange(len(levels)))
    k = np.minimum(height.astype(int), len(levels) - 2)
    t = height - k
    t, here = t * t * (3 - 2 * t), np.arange(len(P))  # without a ridge at the levels
    out = np.zeros(len(V))
    out[trunk] = at[k, here] * (1 - t) + at[k + 1, here] * t
    return out


def _on_limb(V, name, skeleton, body):
    """Millimetres of fat by `limbs` of the file over points of a limb, on either side."""
    table = load(body)["limbs"][name][body]
    start, end = (skeleton.positions[skeleton.index(f"{joint}_r")] for joint in LIMBS[name])
    P = np.c_[-np.abs(V[:, 0]), V[:, 1:]] - start
    along = P @ (end - start) / ((end - start) @ (end - start))
    off = P - along[:, None] * (end - start)
    way = off[:, [0, 2]] / np.maximum(np.linalg.norm(off[:, [0, 2]], axis=1), 1e-9)[:, None]
    front, outer = way[:, 1], -way[:, 0]
    sides = np.stack([np.maximum(s, 0) ** 2 for s in (front, outer, -front, -outer)])
    levels = sorted(table)
    values = np.array([table[level] for level in levels], float)
    return sum(s * np.interp(along, levels, values[:, i]) for i, s in enumerate(sides))


def _at_places(V, name, body):
    """(skin, fat) in millimetres over points of head, hand or foot, on either side: the mean of its places, each
    counting by its nearness."""
    from . import detail

    spec = load(body)
    places = spec["places"][name]
    at = np.array([detail.there(PARTS[name], np.array(place[0]) / 1000) for place in places])
    values = np.array([[place[1] * spec["skin_ratio"].get(name, 1.0), place[2 if body == BODIES[0] else 3]]
                       for place in places])  # fmt: skip
    P = np.c_[-np.abs(V[:, 0]), V[:, 1:]]
    near = 1 / np.maximum(np.linalg.norm(P[:, None] - at, axis=2), NEAREST) ** 3
    return (near @ values / near.sum(axis=1, keepdims=True)).T


def targets(V, area, segment, skeleton, body=None):
    """Skin and fat in metres per vertex of the whole skin before blending. The measured points give the pattern within
    a segment, whose mean over its area `area` (per vertex) is the one measured. `body`: whose measures, where not the
    skeleton's own."""
    body = body or skeleton.body
    spec = load(body)
    here = {name: segment == k for k, name in enumerate(SEGMENTS)}
    skin, fat = np.zeros(len(V)), np.zeros(len(V))
    trunk = _on_trunk(V, np.any([here[name] for name in TRUNK], axis=0), body)
    for name, mine in here.items():
        if not mine.any():
            continue
        if name in PARTS:
            skin[mine], fat[mine] = _at_places(V[mine], name, body)
            continue
        pattern = trunk[mine] if name in TRUNK else np.ones(mine.sum())
        if name in LIMBS:
            pattern = _on_limb(V[mine], name, skeleton, body)
        skin[mine] = spec["skin"][name]
        fat[mine] = pattern * literature_fat(name, body) / np.average(pattern, weights=area[mine])
    return skin / 1000, fat / 1000


def literature_fat(segment, body=BODY):
    """Millimetres of subcutaneous fat in a segment, the mean measured; None where only places are given."""
    return load(body)["fat"][body].get(segment)
