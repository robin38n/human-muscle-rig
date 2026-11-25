"""`pipeline space`: where the surface fails over the range of motion (DESIGN §22).

The rotations rig/limits.yaml gives a limb span a box at each level, `easy` and `limit`. Each rotation alone at its
ends, every pair at the four corners of their ranges, every corner of the box and random poses inside it are posed by
the pipeline's own posing (pose.Motion: the shoulder rhythm, the collarbone and the in-between joints) and judged on
both models by the measures of the release's checks, with the limits for poses. The map lists, per limb and level, the
single rotations and the pairs that fail a measure, ordered by how much of the box fails with them. The tool reads the
built models (build/model.pkl, build/lite.pkl), writes only build/space/ and takes no turn in the run lock.
"""

import inspect
import itertools
import json
import pickle
import time

import numpy as np
import yaml

from . import bake, build, cache, limits, meshops, parallel, pose, rays, stretch, verify
from .paths import BUILD, RIG

OUT = BUILD / "space"
# One side, the left, which the renders' view (bake.VIEW) shows; the right is its mirror image. The arm is the shoulder
# girdle as the rig moves it (the shoulder rhythm turns the blade with a raised arm, the blade's own rotations add to
# that) down to the wrist, without the fingers. A chain takes one angle for each of its joints, as limits.yaml gives it.
LIMBS = {
    "arm": ("scapula_l", "upper_arm_l", "forearm_l", "radius_l", "hand_l"),
    "leg": ("thigh_l", "shin_l", "foot_l", "toes_l"),
    "trunk": ("pelvis", "spine", "neck"),
}
LEVELS = ("easy", "limit")
SAMPLES = 256  # random poses inside each box
CHUNK = 8  # poses a worker measures at a time
RENDERS = 3  # rows of the map per limb and level whose pose is rendered on both models, with --blender
CLOSE = 0.7  # metres the renders show from top to bottom
# the limit for poses each measure is judged by: deformation of the whole body and round the joints of the limb (as
# "limits hold" counts round a joint), the smallest and largest volume of a structure, the share of the facing points
# that cross, how deep (m) an upper arm or thigh and a limb from elbow or knee down reach into the trunk, the share of
# the rays that see through, the shortest and longest path of the stretch
LIMIT = {
    "distorted": verify.LIMITS["pose"]["distorted"],
    "flipped": verify.LIMITS["pose"]["flipped"],
    "distorted round": verify.JOINT_LIMITS["distorted"],
    "flipped round": verify.JOINT_LIMITS["flipped"],
    "volume low": verify.LIMITS["pose"]["volume"][0],
    "volume high": verify.LIMITS["pose"]["volume"][1],
    "crossing": verify.CONTACT_LIMITS["pose"],
    "trunk upper": verify.LIMB_LIMITS["upper"],
    "trunk lower": verify.LIMB_LIMITS["lower"],
    "see-through": verify.SEE_THROUGH["full"],
    "stretch low": verify.STRETCH_BOUNDS[0],
    "stretch high": verify.STRETCH_BOUNDS[1],
    "distorted, lite": verify.LITE_LIMITS["pose"]["distorted"],
    "flipped, lite": verify.LITE_LIMITS["pose"]["flipped"],
    "distorted round, lite": verify.LITE_JOINT_LIMITS["distorted"],
    "flipped round, lite": verify.LITE_JOINT_LIMITS["flipped"],
    "see-through, lite": verify.SEE_THROUGH["lite"],
}
MEASURES = list(LIMIT)
LOW = ("volume low", "stretch low")  # lower bounds; the others are upper ones
HALF = 0.5  # a random pose lies towards an end where it turns at least this share of the way there


def load():
    """The built models: rigged (the full model before the patches, whose surface is the same) and lite."""
    return tuple(pickle.loads((BUILD / name).read_bytes()) for name in ("model.pkl", "lite.pkl"))


def rotations(skeleton, limb, level):
    """[(target, rotation, low, high)] of a limb at a level, in the order of rig/limits.yaml."""
    ranges = limits.load(skeleton)
    return [
        (target, rotation, float(r[level][0]), float(r[level][1]))
        for target in LIMBS[limb]
        for rotation, r in ranges[skeleton.joints(target)[0]].items()
    ]


def joints(skeleton, limb):
    """The joints of a limb, chains spelled out."""
    return [j for target in LIMBS[limb] for j in skeleton.joints(target)]


def poses(rots, samples, seed=0):
    """Angles (n, rotations): each rotation alone at its ends, each pair at the corners of their ranges, every corner of
    the box, each once, then `samples` random poses inside the box."""
    ends = [(low, high) for *_, low, high in rots]
    rows = []
    for size in (1, 2):
        for picked in itertools.combinations(range(len(ends)), size):
            for values in itertools.product(*(ends[i] for i in picked)):
                if all(values):
                    row = [0.0] * len(ends)
                    for i, v in zip(picked, values):
                        row[i] = v
                    rows.append(tuple(row))
    rows += itertools.product(*ends)
    rows = np.array(list(dict.fromkeys(rows)), float).reshape(-1, len(ends))
    low, high = np.array(ends).T
    return np.concatenate([rows, np.random.default_rng(seed).uniform(low, high, (samples, len(ends)))])


def spec(rots, angles):
    """A pose as rig/motion/ writes one: the angles that are not 0."""
    out = {}
    for (target, rotation, *_), angle in zip(rots, angles):
        if angle:
            out.setdefault(target, {})[rotation] = float(angle)
    return out


def label(rots, angles):
    """The angles that are not 0, as `upper_arm.flexion 150 + forearm.flexion 140` (the side left out)."""
    named = [f"{t.removesuffix('_l')}.{r} {a:g}" for (t, r, *_), a in zip(rots, angles) if a]
    return " + ".join(named) or "rest"


def below(skeleton, name):
    """Indices of a joint, its in-between joints and all below it, as "limits hold" takes them."""
    j = skeleton.index(name)
    limb = {j, *skeleton.eases.get(j, ())}
    for k, parent in enumerate(skeleton.parents):  # parents come before their children
        if parent in limb:
            limb.add(k)
    return sorted(limb)


def regions(m, names):
    """{joint: faces round it, all layers in order}, as "limits hold" counts round a joint: the faces between the
    joint with all below it (`below`) and the rest of the body."""
    out = {}
    for name in names:
        limb = below(m.skeleton, name)
        masks = []
        for layer in m.layers.values():
            share = (layer.weights * np.isin(layer.joints, limb)).sum(axis=1)[layer.F]
            masks.append((share.max(axis=1) > 0.05) & (share.min(axis=1) < 0.95))
        out[name] = np.concatenate(masks)
    return out


def faces(m, matrices):
    """verify.deformation for every face at once: (faces that count, distorted, flipped), all layers in order, and the
    volume ratio of every structure (cell)."""
    counted, distorted, flipped, volume = [], [], [], {}
    for layer in m.layers.values():
        V0 = layer.V.astype(np.float64)
        V1 = pose.skin(V0, layer.joints, layer.weights, matrices)
        F = layer.F.astype(np.int64)
        a0, a1 = meshops.face_areas(V0, F), meshops.face_areas(V1, F)
        ok = a0 > 1e-6
        ratio = a1 / np.where(ok, a0, 1.0)
        n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]])
        n1 = np.cross(V1[F[:, 1]] - V1[F[:, 0]], V1[F[:, 2]] - V1[F[:, 0]])
        R = matrices[layer.joints[F[:, 0], 0], :3, :3]
        counted.append(ok)
        distorted.append(ok & ((ratio < verify.STRETCH_LIMIT[0]) | (ratio > verify.STRETCH_LIMIT[1])))
        flipped.append(ok & (np.einsum("ij,ij->i", np.einsum("nij,nj->ni", R, n0), n1) < 0))
        cells = layer.cell[F[:, 0]]
        vol0 = np.bincount(cells, np.einsum("ij,ij->i", V0[F[:, 0]], np.cross(V0[F[:, 1]], V0[F[:, 2]])))
        vol1 = np.bincount(cells, np.einsum("ij,ij->i", V1[F[:, 0]], np.cross(V1[F[:, 1]], V1[F[:, 2]])))
        for cell in np.flatnonzero(vol0):
            volume[int(cell)] = float(vol1[cell] / vol0[cell])
    return np.concatenate(counted), np.concatenate(distorted), np.concatenate(flipped), volume


class Judge:
    """The measures of the release's checks for one pose, on both models: {measure: (value, where)}."""

    def __init__(self, rigged, light, paths):
        sk = rigged.skeleton
        self.skeleton, self.models = sk, {"full": rigged, "lite": light}
        self.motion = pose.Motion(sk, [])  # posing only: no examples, holds or hanging limbs
        self.contacts, self.limbs = verify.Contacts(rigged), verify.Limbs(rigged)
        self.meshes = {variant: rays.joined(m) for variant, m in self.models.items()}
        self.paths, self.rest = paths, [stretch.length(sk, p) for p in paths.values()]
        self.name = {i.cell: i.id for i in rigged.instances}
        self.regions = {}

    def __call__(self, q, names):
        """For local rotations q, the deformation counted round each joint of `names`."""
        sk = self.skeleton
        matrices = pose.skin_matrices(sk, pose.world_matrices(sk, q))
        out = {}
        for variant, m in self.models.items():
            tail = "" if variant == "full" else ", lite"
            if (variant, *names) not in self.regions:
                self.regions[(variant, *names)] = regions(m, names)
            region = self.regions[(variant, *names)]
            counted, distorted, flipped, volume = faces(m, matrices)
            total = max(int(counted.sum()), 1)
            out["distorted" + tail] = (distorted.sum() / total, "")
            out["flipped" + tail] = (flipped.sum() / total, "")
            for kind, bad in (("distorted", distorted), ("flipped", flipped)):
                share = {j: bad[r].sum() / max(int(counted[r].sum()), 1) for j, r in region.items()}
                worst = max(share, key=share.get)
                out[f"{kind} round{tail}"] = (share[worst], worst)
            if variant == "full":
                low, high = min(volume, key=volume.get), max(volume, key=volume.get)
                out["volume low"] = (volume[low], self.name.get(low, f"cell {low}"))
                out["volume high"] = (volume[high], self.name.get(high, f"cell {high}"))
            V, J, W, F = self.meshes[variant]
            back, hit, _ = rays.see_through(pose.skin(V, J, W, matrices), F)
            out["see-through" + tail] = (back / max(hit, 1), "")
        bad = self.contacts.crossed(q) > verify.CROSSING
        pairs = {}
        for a, b in zip(self.contacts.cell[self.contacts.a[bad]], self.contacts.cell[self.contacts.b[bad]]):
            pairs[(a, b)] = pairs.get((a, b), 0) + 1
        top = max(pairs, key=pairs.get, default=None)
        out["crossing"] = (bad.mean(), f"{self.name[int(top[0])]} through {self.name[int(top[1])]}" if top else "")
        depth = self.limbs.depth(q)
        for part, own in (("upper", ~self.limbs.lower), ("lower", self.limbs.lower)):
            k = int(np.argmax(np.where(own, depth, 0.0)))
            cell = int(self.limbs.cell[self.limbs.points[k]])
            out[f"trunk {part}"] = (depth[k], self.name.get(cell, "")) if own[k] and depth[k] > 0 else (0.0, "")
        ratios = [stretch.length(sk, p, q) / r for p, r in zip(self.paths.values(), self.rest)]
        ids = list(self.paths)
        out["stretch low"] = (min(ratios), ids[int(np.argmin(ratios))])
        out["stretch high"] = (max(ratios), ids[int(np.argmax(ratios))])
        return out


_worker = {}


def _setup(paths):
    _worker["judge"] = Judge(*load(), paths)


def _measure(item):
    rots, names, rows = item
    judge = _worker["judge"]
    out = []
    for angles in rows:
        found = judge(judge.motion.solve(spec(rots, angles)), names)
        out.append(([float(found[k][0]) for k in MEASURES], [found[k][1] for k in MEASURES]))
    return out


def measured(rigged, paths, wanted, samples, log=print):
    """{(limb, level): {"rotations", "angles", "values", "where", "seconds"}} for the limbs and levels `wanted`,
    measured in worker processes; reused from build/space/ while models, limits, code and samples are unchanged."""
    sk = rigged.skeleton
    # the code that measures, not the map's: the modules of the release's measures and the functions here that pose
    # and judge
    own = (rotations, joints, poses, spec, below, regions, faces, Judge, _setup, _measure)
    measuring = [*cache.sources("verify", "rays", "stretch", "pose", "meshops", "limits"), *map(inspect.getsource, own)]
    out, todo = {}, []
    for limb, level in wanted:
        rots = rotations(sk, limb, level)
        angles = poses(rots, samples)
        key = cache.key(measuring, BUILD / "model.key", BUILD / "lite.key", RIG / "limits.yaml", RIG / "joints.yaml",
                        stretch.describe(sk, paths), limb, level, angles)  # fmt: skip
        stored, stamp = OUT / f"{limb}-{level}.npz", OUT / f"{limb}-{level}.key"
        out[(limb, level)] = {"rotations": rots, "angles": angles}
        if cache.valid(stamp, key, stored):
            data = np.load(stored)
            out[(limb, level)] |= {"values": data["values"], "where": data["where"], "seconds": float(data["seconds"])}
            log(f"{limb} at {level}: {len(angles)} poses unchanged, reusing {stored.name}")
        else:
            todo.append((limb, level, stored, stamp, key))
    items = [
        ((limb, level), (out[(limb, level)]["rotations"], joints(sk, limb), angles[i : i + CHUNK]))
        for limb, level, *_ in todo
        for angles in [out[(limb, level)]["angles"]]
        for i in range(0, len(angles), CHUNK)
    ]
    if not items:
        return out
    results = {part: [] for part, _ in items}
    total, done, start = sum(len(rows) for _, (*_, rows) in items), 0, time.time()
    log(f"measuring {total} poses on both models in {min(parallel.jobs(), len(items))} worker processes")
    for (part, (*_, rows)), found in zip(items, parallel.imap(_measure, [item for _, item in items], _setup, (paths,))):
        results[part] += found
        done += len(rows)
        if done * 10 // total > (done - len(rows)) * 10 // total:
            log(f"  {done} of {total} poses, {time.time() - start:.0f}s")
    seconds = (time.time() - start) / total  # wall time per pose, shared out by the poses of each part
    OUT.mkdir(parents=True, exist_ok=True)
    for limb, level, stored, stamp, key in todo:
        found = results[(limb, level)]
        part = out[(limb, level)]
        part |= {"values": np.array([v for v, _ in found]), "where": np.array([w for _, w in found], dtype=str),
                 "seconds": seconds * len(found)}  # fmt: skip
        np.savez(stored, values=part["values"], where=part["where"], seconds=part["seconds"])
        stamp.write_text(key)
    return out


def excess(values):
    """How far each value (n, measures) lies past its limit: the value over the limit, or the limit over the value for
    a lower bound; over 1 where it fails."""
    limit = np.array([LIMIT[k] for k in MEASURES])
    low = np.isin(MEASURES, LOW)
    with np.errstate(divide="ignore"):
        return np.where(low, limit / np.maximum(values, 1e-12), values / limit)


def charted(rots, angles, values, where, samples):
    """The map of one limb at one level: per measure, how much of the box fails it (`space`: share of the random
    poses; `corners`: share of the corners; `beyond`: share of the corners that fail without a row below) and the
    worst pose; and the rows: each rotation at an end and each pair at a corner that fails a measure (a pair only where
    neither of its rotations fails it alone), with the share of the corners that contain it and fail (`corners`) and
    of the random poses that turn towards it and fail (`space`), ordered by `space`, then `corners`, then how far
    past the limit."""
    E = excess(values)
    fails = E > 1
    ends = [(low, high) for *_, low, high in rots]
    n, fixed = len(ends), len(angles) - samples
    index = {tuple(row): i for i, row in enumerate(angles[:fixed])}
    corner = np.array([all(a in ends[i] for i, a in enumerate(row)) for row in angles[:fixed]] + [False] * samples)
    inside = angles[fixed:]

    def toward(picked):
        """Corners that contain these (rotation, end) and random poses turned towards them."""
        at = corner.copy()
        near = np.ones(samples, bool)
        for i, e in picked:
            at &= angles[:, i] == e
            near &= inside[:, i] / e >= HALF
        return at, near

    summary, rows = [], []
    for k, measure in enumerate(MEASURES):
        alone = {}
        for i in range(n):
            for e in ends[i]:
                row = tuple(e if j == i else 0.0 for j in range(n))
                if e and row in index:
                    alone[(i, e)] = fails[index[row], k]
        combos = [((i, e),) for (i, e), failed in alone.items() if failed]
        for i, j in itertools.combinations(range(n), 2):
            for ei, ej in itertools.product(ends[i], ends[j]):
                row = tuple(ei if m == i else ej if m == j else 0.0 for m in range(n))
                if ei and ej and fails[index[row], k] and not alone.get((i, ei)) and not alone.get((j, ej)):
                    combos.append(((i, ei), (j, ej)))
        beyond = corner & fails[:, k]
        for picked in combos:
            row = tuple(dict(picked).get(m, 0.0) for m in range(n))
            at, near = toward(picked)
            beyond &= ~at
            p = index[row]
            rows.append({
                "measure": measure, "combination": label(rots, row), "angles": list(row),
                "value": float(values[p, k]), "limit": LIMIT[measure], "excess": float(E[p, k]),
                "where": str(where[p, k]),
                "corners": float(fails[at, k].mean()) if at.any() else 0.0,
                "space": float((near & fails[fixed:, k]).mean()) if samples else 0.0,
            })  # fmt: skip
        worst = int(np.argmax(E[:, k]))
        summary.append({
            "measure": measure, "limit": LIMIT[measure],
            "space": float(fails[fixed:, k].mean()) if samples else 0.0,
            "corners": float(fails[corner, k].mean()) if corner.any() else 0.0,
            "beyond": float(beyond.sum() / max(corner.sum(), 1)),
            "worst": float(values[worst, k]), "where": str(where[worst, k]), "pose": label(rots, angles[worst]),
        })  # fmt: skip
    rows.sort(key=lambda r: (-r["space"], -r["corners"], -r["excess"]))
    return summary, rows


def shown(measure, value):
    """A value as the map writes it: shares in per cent, depths in mm, ratios as they are."""
    if measure.startswith(("volume", "stretch")):
        return f"{value:.2f}"
    if measure.startswith("trunk"):
        return f"{value * 1000:.1f} mm"
    return f"{value:.2%}" if not measure.startswith("see-through") else f"{value:.3%}"


def written(charts, log=print):
    """build/space/map.json (everything) and map.md (the summary and the first rows of each limb and level)."""
    (OUT / "map.json").write_text(json.dumps({f"{limb} {level}": c for (limb, level), c in charts.items()}, indent=1))
    lines = ["# The pose space", "", "Written by `pipeline space` (DESIGN §22). Shares of the random poses (space) and"
             " of the corners of the box (corners) that fail; values against the limits for poses.", ""]  # fmt: skip
    for (limb, level), c in charts.items():
        lines += [f"## {limb}, {level}", "", f"{c['poses']} poses ({c['corners']} corners, {c['samples']} random), "
                  f"{c['seconds']:.0f} s.", "", "| measure | limit | space | corners | beyond | worst | where | pose |",
                  "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for s in c["summary"]:
            lines.append(
                f"| {s['measure']} | {shown(s['measure'], s['limit'])} | {s['space']:.0%} | {s['corners']:.0%} "
                f"| {s['beyond']:.0%} | {shown(s['measure'], s['worst'])} | {s['where']} | {s['pose']} |"
            )
        lines += ["", "| combination | measure | value | where | space | corners |", "|---|---|---|---|---|---|"]
        for r in c["rows"][:25]:
            lines.append(f"| {r['combination']} | {r['measure']} | {shown(r['measure'], r['value'])} | {r['where']} "
                         f"| {r['space']:.0%} | {r['corners']:.0%} |")  # fmt: skip
        if len(c["rows"]) > 25:
            lines.append(f"| and {len(c['rows']) - 25} more in map.json | | | | | |")
        drawn = [f"{r['render']} ({r['combination']}, {r['measure']})" for r in c["rows"] if "render" in r]
        lines += ["", f"Renders, both models (`_lite`): {'; '.join(drawn)}."] if drawn else []
        lines.append("")
    (OUT / "map.md").write_text("\n".join(lines))
    log(f"map in {OUT / 'map.md'}")


def close_up(m, q, root, where, fallback):
    """Centre and view (azimuth, elevation) of a close-up of a row: on the structure it names, from the side it faces
    (a limb all round, from the side it lies on, seen from the pelvis), or on the joint it names (else `fallback`) in
    bake.VIEW."""
    sk = m.skeleton
    matrices = pose.skin_matrices(sk, pose.world_matrices(sk, q, root))
    cell = {i.id: i.cell for i in m.instances}.get(where)
    if cell is None:
        return pose.world_matrices(sk, q, root)[sk.index(where if where in sk.names else fallback), :3, 3], bake.VIEW
    P, N = [], []
    for layer in m.layers.values():
        V = pose.skin(layer.V.astype(np.float64), layer.joints, layer.weights, matrices)
        mine = layer.cell == cell
        if mine.any():
            P.append(V[mine])
            N.append(meshops.vertex_normals(V, layer.F.astype(np.int64))[mine])
    centre, n = np.concatenate(P).mean(axis=0), np.concatenate(N).mean(axis=0)
    if np.hypot(n[0], n[2]) < 0.2:
        n = centre - pose.world_matrices(sk, q, root)[sk.index("pelvis"), :3, 3]
    return centre, (np.degrees(np.arctan2(n[0], n[2])), bake.VIEW[1])


def renders(rigged, light, charts, log=print):
    """Blender close-ups, CLOSE metres high, of the first row of each measure in the map of each limb and level (at most
    RENDERS of them), on both models, the structure the row names highlighted (in x-ray where it loses its volume), in
    build/space/renders/."""
    from . import blender_ops, fixtures, render

    shots = yaml.safe_load(open(RIG / "shots.yaml", encoding="utf-8"))
    look = {"highlightColor": shots["highlight_color"], "roleColors": shots["role_colors"],
            "xrayOpacity": shots["xray_opacity"], "propColor": shots["prop_color"]}  # fmt: skip
    release = build.Release(rigged, rigged, light, [], {})
    motion = pose.Motion(rigged.skeleton, [])
    folder = OUT / "renders"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    for (limb, level), c in charts.items():
        drawn = set()
        for row in c["rows"]:
            if row["measure"] in drawn or len(drawn) == RENDERS:
                continue
            drawn.add(row["measure"])
            name = f"{limb}_{level}_{len(drawn)}"
            motion.poses[name] = spec(c["rotations"], row["angles"])
            q, root = fixtures.shot_pose(rigged, [], motion, {"pose": name})
            centre, view = close_up(rigged, q, root, row["where"], LIMBS[limb][0])
            mode = "xray" if row["measure"].startswith("volume") else "normal"  # a structure that collapses lies deep
            cells = fixtures.highlight_cells(rigged.instances, {"structures": [row["where"]]}, mode)
            shot = {"name": name, "pose": name, "mode": mode, "highlightCells": cells}
            for variant in ("full", "lite"):
                path = folder / f"{name}{'' if variant == 'full' else '_lite'}.png"
                layers = render.shot_layers(release, motion, shot, look, variant)
                blender_ops.render(layers, path, *view, tuple(centre), CLOSE, tuple(shots["size"]))
            row["render"] = f"renders/{name}.png"
    log(f"renders in {folder}")


def run(limbs=tuple(LIMBS), levels=LEVELS, samples=SAMPLES, blender=False, log=print):
    """Measure the pose space of these limbs at these levels and write the map; with `blender` render its first rows."""
    rigged, light = load()
    paths = bake.stretch_paths(rigged)  # those of the metadata, from the model
    wanted = [(limb, level) for limb in limbs for level in levels]
    found = measured(rigged, paths, wanted, samples, log)
    charts = {}
    for part in wanted:
        f = found[part]
        summary, rows = charted(f["rotations"], f["angles"], f["values"], f["where"], samples)
        corners = sum(all(a in (lo, hi) for a, (*_, lo, hi) in zip(row, f["rotations"])) for row in f["angles"])
        charts[part] = {"rotations": f["rotations"], "poses": len(f["angles"]), "corners": int(corners),
                        "samples": samples, "seconds": f["seconds"], "summary": summary, "rows": rows}  # fmt: skip
    if blender:
        renders(rigged, light, charts, log)
    written(charts, log)
    return charts
