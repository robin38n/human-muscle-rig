import numpy as np

from .. import meshops, native, pose, rays

ARMS = {
    " ".join(f"{rotation} {angle}" for rotation, angle in arm.items()): {"upper_arm": arm}
    for arm in ({"flexion": 120}, {"flexion": 150}, {"flexion": 180}, {"abduction": 120},
                {"abduction": 150, "rotation": 45}, {"abduction": 170, "rotation": 55})
}  # fmt: skip
HANG = {"upper_arm": {"flexion": 157, "abduction": -6, "rotation": -6}, "shoulder": {"elevation": 21}}
SHRUG = {"scapula": {"elevation": 10}, "shoulder": {"elevation": 20}}
BEHIND = ({"azimuth": 150, "elevation": 0}, {"azimuth": 180, "elevation": 0}, {"azimuth": 210, "elevation": 0},
          {"azimuth": 180, "elevation": 25})  # fmt: skip
BEFORE = ({"azimuth": 0, "elevation": 0}, {"azimuth": 345, "elevation": 0}, {"azimuth": 330, "elevation": 0},
          {"azimuth": 345, "elevation": -25})  # fmt: skip
STEP = 0.004
BENEATH = ("ribs", "intercostals", "serratus_anterior", "serratus_posterior_superior", "serratus_posterior_inferior",
           "erector_spinae", "subscapularis")  # fmt: skip
ROUND_THE_CORNER = 0.07
SPINE = 0.03
ARMPIT = 0.06
CREASE = 45
LIMITS = {"open": 0.0002, "corner": 0.00025, "armpit": 0.0002, "creased": 0.09}
SAID = {"open": ("{:.1f} cm2 a side open beside the blade", 1e4),
        "corner": ("{:.1f} cm2 a side of what lies beneath bare round its lower corner", 1e4),
        "armpit": ("{:.1f} cm2 of the blade or an inside in the armpit", 1e4),
        "creased": ("{:.1f} % of the deltoid creased", 100)}  # fmt: skip


def _angles(V, F, pairs):
    normals = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", *normals[pairs.T]), -1, 1)))


def measure(m, arm):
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
        seen = native.looks(P, F, [rays.looking(view) for view in views], STEP)
        return float(sum((there[face] & (bare[face] | inside)).sum() for face, inside in seen) * STEP**2 / len(views))

    corner = (matrices[sk.index("blade_angle_r")] @ np.append(sk.positions[sk.index("blade_angle_r")], 1))[:2]
    round_the_corner = np.hypot(np.abs(x) + corner[0], y - corner[1]) < ROUND_THE_CORNER
    deltoid = F[of("deltoid_anterior", "deltoid_lateral", "deltoid_posterior")]
    pairs = meshops.adjacent(np.unique(V, axis=0, return_inverse=True)[1].ravel()[deltoid])[1]
    turned = _angles(P, deltoid, pairs) - _angles(V, deltoid, pairs)
    size = meshops.face_areas(V, deltoid)[pairs].sum(axis=1)
    return {
        "open": met(BEHIND, trunk & (np.abs(x) > SPINE), of(*BENEATH)) / 2,
        "corner": met(BEHIND, trunk & (np.abs(x) > SPINE) & round_the_corner, of(*BENEATH)) / 2,
        "armpit": met(BEFORE, trunk & (x < joint[0] + ARMPIT), of("scapula")),
        "creased": float(size[turned > CREASE].sum() / size.sum()),
    }


def check_shoulders(m):
    found = {name: measure(m, arm) for name, arm in ARMS.items()}
    hang = measure(m, HANG)
    found["as in a hang"] = {what: hang[what] for what in ("armpit", "corner")}
    found["blades drawn up"] = {"corner": measure(m, SHRUG)["corner"]}
    found["at rest"] = {"corner": measure(m, {})["corner"]}
    parts, ok = [], True
    for what, (text, scale) in SAID.items():
        worst = max((arm for arm in found if what in found[arm]), key=lambda arm: found[arm][what])
        value, limit = found[worst][what], LIMITS[what]
        ok &= value <= limit
        parts.append(f"{text.format(value * scale)} ({worst}; limit {limit * scale:g})")
    return ok, f"arms raised {len(ARMS)} ways, in a hang, blades drawn up and at rest: at most " + ", ".join(parts)
