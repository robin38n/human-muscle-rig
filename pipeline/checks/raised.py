"""Both arms raised to the end, forwards and sideways, and as in a hang (ADR 9): seen from behind the back is closed
beside the blades, seen from the front the armpit shows neither the blade's edge nor a muscle's inside, and the deltoid
is not crumpled. See-through sees none of the back's: it counts only what is met from its inside, and ribs bare
in an opening are met from outside; and it limits only the examples, not the ends of the range."""

import numpy as np

from .. import meshops, pose, rays
from . import keep_worst

# both arms raised, forwards and out to the side, to the end; sideways they have to turn out from about 120 degrees on
# (`arm_turn` in rig/limits.yaml)
ARMS = {
    " ".join(f"{rotation} {angle}" for rotation, angle in arm.items()): {"upper_arm": arm}
    for arm in ({"flexion": 120}, {"flexion": 150}, {"flexion": 180}, {"abduction": 120},
                {"abduction": 150, "rotation": 45}, {"abduction": 170, "rotation": 55})
}  # fmt: skip
# of a hang only the armpit is judged: the triangle beside the blade shows two ribs in it (ADR 9, known limits)
HANG = {"upper_arm": {"flexion": 157, "abduction": -6, "rotation": -6}, "shoulder": {"elevation": 21}}
BEHIND = ({"azimuth": 150, "elevation": 0}, {"azimuth": 180, "elevation": 0}, {"azimuth": 210, "elevation": 0},
          {"azimuth": 180, "elevation": 25})  # fmt: skip
BEFORE = ({"azimuth": 0, "elevation": 0}, {"azimuth": 345, "elevation": 0}, {"azimuth": 330, "elevation": 0},
          {"azimuth": 345, "elevation": -25})  # fmt: skip
STEP = 0.004  # metres between the rays
# what no view should meet there; the lower rhomboid shows in a body too, in the triangle that trapezius, latissimus and
# the blade leave open as the blade swings out
BENEATH = ("ribs", "intercostals", "serratus_anterior", "serratus_posterior_superior", "serratus_posterior_inferior",
           "erector_spinae", "subscapularis")  # fmt: skip
SPINE = 0.03  # metres from the midline up to which the spine is bare at rest
ARMPIT = 0.06  # metres from the shoulder joint towards the midline up to which the armpit is looked into
CREASE = 45  # degrees more than at rest between two faces of the deltoid
# square metres a side, square metres, and a share. As laid now 0.00011, 0.00012 and 0.087, and the deltoid folds where
# it is drawn together over the shoulder; with deltoid, trapezius and rhomboids strung between their ends it crumpled,
# 0.12, and with subscapularis as thin as the source has it the armpit showed 0.0009
LIMITS = {"open": 0.0002, "armpit": 0.0002, "creased": 0.09}
SAID = {"open": ("{:.1f} cm2 a side open beside the blade", 1e4),
        "armpit": ("{:.1f} cm2 of the blade or an inside in the armpit", 1e4),
        "creased": ("{:.1f} % of the deltoid creased", 100)}  # fmt: skip


def _angles(V, F, pairs):
    """Degrees between the two faces of each of `pairs`."""
    normals = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", *normals[pairs.T]), -1, 1)))


def measure(m, arm):
    """With both arms raised so: "open", the square metres on a side of what lies BENEATH the broad muscles of the back,
    or of an inside, that the views from BEHIND meet beside the spine; "armpit", those of the blade's bone or of an
    inside that the views from BEFORE meet in the right armpit; and "creased", the share of the deltoid at whose edges
    it folds over CREASE."""
    sk = m.skeleton
    layers = [layer for name, layer in m.layers.items() if name != "shell"]
    matrices = pose.matrices(sk, arm)
    V, F = meshops.merge([(layer.V.astype(float), layer.F.astype(np.int64)) for layer in layers])
    P = np.concatenate([pose.skin(la.V.astype(float), la.joints, la.weights, matrices) for la in layers])
    cell = np.concatenate([layer.cell[layer.F[:, 0]] for layer in layers])

    def of(*ids):
        return np.isin(cell, [i.cell for i in m.instances if i.structure.id in ids])

    x, y, _ = P[F].mean(axis=1).T
    waist, shoulder = (sk.positions[sk.index(name)] for name in ("spine_03", "upper_arm_r"))
    joint = matrices[sk.index("scapula_r")] @ np.append(shoulder, 1)
    trunk = (y > waist[1]) & (y < joint[1])

    def met(views, there, bare):
        """The square metres of `bare` faces and of insides `there` that a view meets, the mean of these."""
        seen = (rays.first_hits(P, F, rays.looking(view), STEP) for view in views)
        return float(sum((there[face] & (bare[face] | inside)).sum() for face, inside in seen) * STEP**2 / len(views))

    deltoid = F[of("deltoid_anterior", "deltoid_lateral", "deltoid_posterior")]
    pairs = meshops.adjacent(np.unique(V, axis=0, return_inverse=True)[1].ravel()[deltoid])[1]
    turned = _angles(P, deltoid, pairs) - _angles(V, deltoid, pairs)
    size = meshops.face_areas(V, deltoid)[pairs].sum(axis=1)
    return {
        "open": met(BEHIND, trunk & (np.abs(x) > SPINE), of(*BENEATH)) / 2,
        "armpit": met(BEFORE, trunk & (x < joint[0] + ARMPIT), of("scapula")),
        "creased": float(size[turned > CREASE].sum() / size.sum()),
    }


def check_shoulders(m, values=None):
    """`values`: what each way of raising them measures (checks.keep_worst)."""
    found = {name: measure(m, arm) for name, arm in ARMS.items()}
    found["as in a hang"] = {"armpit": measure(m, HANG)["armpit"]}
    for arm, by in found.items():
        for what, value in by.items():
            keep_worst(values, f"arms {arm}", "full", f"raised_{what}", value)
    parts, ok = [], True
    for what, (text, scale) in SAID.items():
        worst = max((arm for arm in found if what in found[arm]), key=lambda arm: found[arm][what])
        value, limit = found[worst][what], LIMITS[what]
        ok &= value <= limit
        parts.append(f"{text.format(value * scale)} ({worst}; limit {limit * scale:g})")
    return ok, f"arms raised {len(ARMS)} ways: at most " + ", ".join(parts)
