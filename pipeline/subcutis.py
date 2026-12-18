"""The skin and the subcutaneous fat over the body by segment (rig/subcutis.yaml, ADR 44).

Every point under the skin belongs to a segment of the body by its nearest bone, a limb's only where the nearest
structure moves with that limb (the gluteal muscles, pectoral and latissimus move with the trunk). The trunk is divided
into front and back by the plane through shoulders and hips, its front into chest and abdomen at the lower end of the
sternum; its pelvis below the iliac crest, behind that plane or beside the anterior superior iliac spine, is buttocks
and hips. `skin` and `fat` give, on the lattice, the thickness of the skin and of the fat beneath it that each point's
segment has, blended between segments.
"""

import functools

import numpy as np
import yaml
from scipy import ndimage

from .paths import BODIES, BODY, RIG

SEGMENTS = ("head", "neck", "chest", "abdomen", "back", "buttocks", "upper_arm", "forearm", "hand", "thigh",
            "lower_leg", "foot")  # fmt: skip
FAT_OF = {"chest": "front", "abdomen": "front"}  # the literature measures the trunk's front as one
BONES = {  # the segment of a point by its nearest bone; the trunk's bones give chest, abdomen, back or buttocks
    "head": ("skull", "mandible"),
    "neck": ("cervical_vertebrae",),
    "upper_arm": ("humerus",),
    "forearm": ("radius", "ulna"),
    "hand": ("hand_bones",),
    "thigh": ("femur", "patella"),
    "lower_leg": ("tibia", "fibula"),
    "foot": ("foot_bones",),
}
ARM = BONES["upper_arm"] + BONES["forearm"] + BONES["hand"]
LEG = BONES["thigh"] + BONES["lower_leg"] + BONES["foot"]


@functools.cache
def load(body=BODY):
    """rig/subcutis.yaml; for another body than the male one its skin times the body's ratios (`subcutis` in
    rig/bodies/<body>.yaml) and those of its fat under `fat_ratio`, by segment."""
    spec = yaml.safe_load(open(RIG / "subcutis.yaml", encoding="utf-8"))
    if body != BODIES[0]:
        from . import shape

        own = shape.load(body)["subcutis"]
        spec["skin"] = {name: value * own["skin"].get(name, 1.0) for name, value in spec["skin"].items()}
        spec["fat_ratio"] = own["fat"]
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


def _blended(grid, inside, seg, values):
    """Metres over every voxel of the lattice (right half): its segment's of `values` (millimetres by SEGMENTS),
    blended over `blend` between segments."""
    sigma = load()["blend"] / 2 / grid.h
    values = np.asarray(values, np.float32) / 1000
    field = ndimage.gaussian_filter(np.where(inside, values[seg], 0).astype(np.float32), sigma)
    return field / np.maximum(ndimage.gaussian_filter(inside.astype(np.float32), sigma), 1e-6)


def skin(grid, inside, seg):
    """Metres of skin over every voxel of the lattice (right half), blended between segments."""
    return _blended(grid, inside, seg, [load()["skin"][s] for s in SEGMENTS])


def fat(grid, inside, seg):
    """Metres of fat under the skin over every voxel of the lattice (right half), blended between segments."""
    return _blended(grid, inside, seg, [literature_fat(s) for s in SEGMENTS])


def literature_fat(segment, body=BODY):
    """Millimetres of subcutaneous fat in a segment: lean young men's (rig/subcutis.yaml), for another body times its
    ratio."""
    spec = load(body)
    return spec["fat"][FAT_OF.get(segment, segment)] * spec.get("fat_ratio", {}).get(segment, 1.0)
