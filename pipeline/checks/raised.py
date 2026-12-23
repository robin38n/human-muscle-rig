"""Both arms raised to the end, forwards and sideways (ADR 9): seen from behind the back is closed beside the blades,
the latissimus lies on the body and the deltoid is not crumpled. See-through sees none of it: it counts only what is met
from its inside, and ribs bare in an opening are met from outside; and it limits only the examples, not the ends of the
range."""

import numpy as np
from scipy.spatial import cKDTree

from .. import drape, meshops, pose, rays
from .cover import ARMS

BEHIND = ({"azimuth": 150, "elevation": 0}, {"azimuth": 180, "elevation": 0}, {"azimuth": 210, "elevation": 0},
          {"azimuth": 180, "elevation": 25})  # fmt: skip
STEP = 0.004  # metres between the rays
BENEATH = ("ribs", "intercostals", "rhomboids", "serratus_anterior", "serratus_posterior_superior",
           "serratus_posterior_inferior", "erector_spinae", "subscapularis")  # fmt: skip
SPINE = 0.03  # metres from the midline up to which the spine is bare at rest
LIES = 0.012  # metres up to which the latissimus lies on something at rest
APART = 0.003  # metres between the points that stand for the surface of what it lies on
CREASE = 45  # degrees more than at rest between two faces of the deltoid
# square metres a side, metres, a share. With deltoid, trapezius and rhomboids strung between their ends, and the
# latissimus all along, they were 0.00095, 0.032 and 0.12; in release 1.1.0, on another shoulder, 0.00033, 0.024, 0.066
LIMITS = {"open": 0.00025, "off": 0.025, "creased": 0.065}
SAID = {
    "open": ("{:.1f} cm2 a side open beside the blade", 1e4),
    "off": ("latissimus {:.0f} mm off the body", 1e3),
    "creased": ("{:.1f} % of the deltoid creased", 100),
}


def _angles(V, F, pairs):
    """Degrees between the two faces of each of `pairs`."""
    normals = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", *normals[pairs.T]), -1, 1)))


def measure(m, arm):
    """With both arms raised so: "open", the square metres on a side of what lies beneath the broad muscles of the back,
    or of an inside, that the views from BEHIND meet beside the spine; "off", how far a fiftieth of what of the
    latissimus lies on something at rest stands off it at least; and "creased", the share of the deltoid at whose edges
    it folds over CREASE."""
    sk = m.skeleton
    layers = [layer for name, layer in m.layers.items() if name != "shell"]
    matrices = drape.matrices(sk, {"upper_arm": arm})
    V, F = meshops.merge([(layer.V.astype(float), layer.F.astype(np.int64)) for layer in layers])
    P = np.concatenate([pose.skin(la.V.astype(float), la.joints, la.weights, matrices) for la in layers])
    cell = np.concatenate([layer.cell[layer.F[:, 0]] for layer in layers])

    def of(*ids):
        return np.isin(cell, [i.cell for i in m.instances if i.structure.id in ids])

    x, y, _ = P[F].mean(axis=1).T
    waist, shoulder = (sk.positions[sk.index(name)] for name in ("spine_03", "upper_arm_r"))
    top = (matrices[sk.index("scapula_r")] @ np.append(shoulder, 1))[1]
    back, beneath = (np.abs(x) > SPINE) & (y > waist[1]) & (y < top), of(*BENEATH)
    met = 0
    for view in BEHIND:
        face, inside = rays.first_hits(P, F, rays.looking(view), STEP)
        met += (back[face] & (beneath[face] | inside)).sum()

    lat, right = of("latissimus_dorsi"), x < 0
    points, others = np.unique(F[lat & right]), F[~lat & right]
    off = [cKDTree(meshops.surface_points(Q, others, APART)[0]).query(Q[points])[0] for Q in (V, P)]

    deltoid = F[of("deltoid_anterior", "deltoid_lateral", "deltoid_posterior")]
    pairs = meshops.adjacent(np.unique(V, axis=0, return_inverse=True)[1].ravel()[deltoid])[1]
    turned = _angles(P, deltoid, pairs) - _angles(V, deltoid, pairs)
    size = meshops.face_areas(V, deltoid)[pairs].sum(axis=1)
    return {
        "open": float(met * STEP**2 / len(BEHIND) / 2),
        "off": float(np.quantile(off[1][off[0] < LIES], 0.98)),
        "creased": float(size[turned > CREASE].sum() / size.sum()),
    }


def check_shoulders(m):
    found = {name: measure(m, arm) for name, arm in ARMS.items()}
    parts, ok = [], True
    for what, (text, scale) in SAID.items():
        worst = max(found, key=lambda arm: found[arm][what])
        value, limit = found[worst][what], LIMITS[what]
        ok &= value <= limit
        parts.append(f"{text.format(value * scale)} ({worst}; limit {limit * scale:g})")
    return ok, f"arms raised {len(ARMS)} ways: at most " + ", ".join(parts)
