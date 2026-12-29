import itertools
import json
import pickle
import time
from functools import partial

import numpy as np

from . import bake, build, kept, limits, meshops, parallel, pose, rays, stretch, tables, verify
from .checks import body
from .paths import BUILD, RIG

OUT = BUILD / "space"
LIMBS = {
    "arm": ("scapula_l", "upper_arm_l", "forearm_l", "radius_l", "hand_l"),
    "leg": ("thigh_l", "shin_l", "foot_l", "toes_l"),
    "trunk": ("pelvis", "spine", "neck"),
}
LEVELS = ("easy", "limit")
SAMPLES = 256
CHUNK = 8
RENDERS = 3
CLOSE = 0.7
LIMIT = {
    "distorted": verify.LIMITS["pose"]["distorted"],
    "flipped": verify.LIMITS["pose"]["flipped"],
    "distorted round": verify.JOINT_LIMITS["distorted"],
    "flipped round": verify.JOINT_LIMITS["flipped"],
    "volume low": verify.LIMITS["pose"]["volume"][0],
    "volume high": verify.LIMITS["pose"]["volume"][1],
    "crossing": verify.CONTACT_LIMITS["pose"],
    **{f"trunk {part}": limit for part, limit in verify.LIMB_LIMITS.items()},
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
LOW = ("volume low", "stretch low")
HALF = 0.5


def load():
    return tuple(pickle.loads((BUILD / name).read_bytes()) for name in ("model.pkl", "lite.pkl"))


def rotations(skeleton, limb, level):
    spans = limits.spans(skeleton)
    return [
        (target, rotation, float(r[level][0]), float(r[level][1]))
        for target in LIMBS[limb]
        for rotation, r in spans[target.removesuffix("_l")].items()
    ]


def joints(skeleton, limb):
    return [j for target in LIMBS[limb] for j in skeleton.joints(target)]


STEPS = 32


def poses(rots, samples, seed=0, allowed=None):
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
    towards = np.sign(rows).astype(int)
    low, high = np.array(ends).T
    rng, inside = np.random.default_rng(seed), np.zeros((0, len(ends)))
    if allowed is not None:
        rows = reached(rows, allowed)
    while len(inside) < samples:
        drawn = rng.uniform(low, high, (samples if allowed is None else 8 * samples, len(ends)))
        inside = np.concatenate([inside, drawn if allowed is None else drawn[allowed(drawn)]])
    return np.concatenate([rows, inside[:samples]]), towards


def reached(rows, allowed):
    rows = np.array(rows, float)
    out = np.flatnonzero(~allowed(rows))
    if not len(out):
        return rows
    share = np.linspace(0, 1, STEPS + 1)
    free = np.stack([allowed(rows[out] * s) for s in share[1:]], axis=1)
    k = np.argmin(free, axis=1)
    inside, past = share[k], share[k + 1]
    for _ in range(8):
        middle = (inside + past) / 2
        ok = allowed(rows[out] * middle[:, None])
        inside, past = np.where(ok, middle, inside), np.where(ok, past, middle)
    rows[out] = np.round(rows[out] * inside[:, None], 2)
    return rows


def allowed(skeleton, rots, level):
    together = limits.Together(skeleton)

    def check(angles):
        named = []
        for row in angles:
            named.append({})
            for target, turns in spec(rots, row, skeleton).items():
                for rotation, angle in turns.items():
                    joints = skeleton.joints(target)
                    for joint, a in zip(joints, angle if isinstance(angle, list) else [angle] * len(joints)):
                        named[-1].setdefault(joint, {})[rotation] = a
        return (together.excess(named, level) <= 1e-3).all(axis=1)

    return check


def spec(rots, angles, skeleton=None):
    out = {}
    for (target, rotation, *_), angle in zip(rots, angles):
        if angle:
            angle = float(angle)
            out.setdefault(target, {})[rotation] = (
                angle if skeleton is None else limits.shared(skeleton, target, rotation, angle)
            )
    return out


def label(rots, angles):
    named = [f"{t.removesuffix('_l')}.{r} {a:g}" for (t, r, *_), a in zip(rots, angles) if a]
    return " + ".join(named) or "rest"


class Judge:
    def __init__(self, rigged, light, paths):
        sk = rigged.skeleton
        self.skeleton, self.models = sk, {"full": rigged, "lite": light}
        self.motion = pose.Motion(sk, [])
        self.contacts, self.limbs = verify.Contacts(rigged), verify.Limbs(rigged, light)
        self.faces = {variant: body.Faces(m) for variant, m in self.models.items()}
        self.meshes = {variant: rays.joined(m) for variant, m in self.models.items()}
        self.paths, self.rest = paths, stretch.lengths_at_rest(sk, paths)
        self.name = {i.cell: i.id for i in rigged.instances}
        self.regions = {}

    def __call__(self, q, names):
        sk = self.skeleton
        world = pose.world_matrices(sk, q)
        matrices = pose.skin_matrices(sk, world)
        out = {}
        for variant, faces in self.faces.items():
            tail = "" if variant == "full" else ", lite"
            if (variant, *names) not in self.regions:
                around = {name: faces.between(sk.limb(sk.index(name))) for name in names}
                self.regions[(variant, *names)] = around
            judged = faces.of(q)
            *whole, volume = faces.shares(judged)
            around = {name: faces.shares(judged, own) for name, own in self.regions[(variant, *names)].items()}
            for k, kind in enumerate(("distorted", "flipped")):
                out[kind + tail] = (whole[k], "")
                worst = max(around, key=lambda name: around[name][k])
                out[f"{kind} round{tail}"] = (around[worst][k], worst)
            if variant == "full":
                low, high = min(volume, key=volume.get), max(volume, key=volume.get)
                out["volume low"] = (volume[low], self.name.get(low, f"cell {low}"))
                out["volume high"] = (volume[high], self.name.get(high, f"cell {high}"))
            V, J, W, F = self.meshes[variant]
            back, hit, _ = rays.see_through(pose.skin(V, J, W, matrices), F, fronts=False)
            out["see-through" + tail] = (back / max(hit, 1), "")
        bad = self.contacts.crossed(q) > verify.CROSSING
        top = body.most_crossed(self.contacts, bad)
        out["crossing"] = (bad.mean(), f"{self.name[int(top[0])]} through {self.name[int(top[1])]}" if top else "")
        for part, (k, depth) in body.deepest(self.limbs, self.limbs(matrices[None])[0]).items():
            cell = int(self.limbs.cell[self.limbs.points[k]])
            out[f"trunk {part}"] = (depth, self.name.get(cell, "") if depth > 0 else "")
        frames = stretch.Frames(sk, q, world)
        ratios = [stretch.length(sk, p, frames=frames) / r for p, r in zip(self.paths.values(), self.rest)]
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
        found = judge(judge.motion.solve(spec(rots, angles, judge.skeleton)), names)
        out.append(([float(found[k][0]) for k in MEASURES], [found[k][1] for k in MEASURES]))
    return out


def measured(rigged, paths, wanted, samples, log=print):
    sk = rigged.skeleton
    parts = {}
    for limb, level in wanted:
        rots = rotations(sk, limb, level)
        angles, towards = poses(rots, samples, allowed=allowed(sk, rots, level))
        parts[(limb, level)] = {"rotations": rots, "angles": angles, "towards": towards}
    wanted = [(limb, level, part["rotations"], part["angles"]) for (limb, level), part in parts.items()]

    def measure(todo):
        items = [
            ((limb, level), (rots, joints(sk, limb), angles[i : i + CHUNK]))
            for limb, level, rots, angles in todo
            for i in range(0, len(angles), CHUNK)
        ]
        results = {(limb, level): [] for limb, level, *_ in todo}
        total, done, start = sum(len(rows) for _, (*_, rows) in items), 0, time.time()
        log(f"measuring {total} poses on both models in {min(parallel.jobs(), len(items))} worker processes")
        measuring = parallel.imap(_measure, [item for _, item in items], _setup, (paths,))
        for (part, (*_, rows)), found in zip(items, measuring):
            results[part] += found
            done += len(rows)
            if done * 10 // total > (done - len(rows)) * 10 // total:
                log(f"  {done} of {total} poses, {time.time() - start:.0f}s")
        seconds = (time.time() - start) / total
        return [
            {
                "values": np.array([v for v, _ in found]),
                "where": np.array([w for _, w in found], dtype=str),
                "seconds": seconds * len(found),
            }  # fmt: skip
            for found in results.values()
        ]

    for (limb, level, *_), found in zip(wanted, kept.each("space", measure, wanted, stretch.describe(sk, paths))):
        parts[(limb, level)] |= found
    return parts


def excess(values):
    limit = np.array([LIMIT[k] for k in MEASURES])
    low = np.isin(MEASURES, LOW)
    with np.errstate(divide="ignore"):
        return np.where(low, limit / np.maximum(values, 1e-12), values / limit)


def cornered(rots, towards):
    return np.array([all(t or not low or not high for t, (*_, low, high) in zip(row, rots)) for row in towards], bool)


def charted(rots, angles, towards, values, where, samples):
    E = excess(values)
    fails = E > 1
    ends = [(low, high) for *_, low, high in rots]
    n, fixed = len(ends), len(angles) - samples
    index = {tuple(row): i for i, row in enumerate(towards.tolist())}
    corner = np.concatenate([cornered(rots, towards), np.zeros(samples, bool)])
    signs = np.concatenate([towards, np.zeros((samples, n), int)])
    inside = angles[fixed:]

    def toward(picked):
        at = corner.copy()
        near = np.ones(samples, bool)
        for i, side in picked:
            at &= signs[:, i] == side
            near &= inside[:, i] / ends[i][side > 0] >= HALF
        return at, near

    summary, rows = [], []
    for k, measure in enumerate(MEASURES):
        alone = {}
        for i in range(n):
            for side in (-1, 1):
                row = tuple(side if j == i else 0 for j in range(n))
                if row in index:
                    alone[(i, side)] = fails[index[row], k]
        combos = [((i, side),) for (i, side), failed in alone.items() if failed]
        for i, j in itertools.combinations(range(n), 2):
            for a, b in itertools.product((-1, 1), (-1, 1)):
                row = tuple(a if m == i else b if m == j else 0 for m in range(n))
                if row in index and fails[index[row], k] and not alone.get((i, a)) and not alone.get((j, b)):
                    combos.append(((i, a), (j, b)))
        beyond = corner & fails[:, k]
        for picked in combos:
            at, near = toward(picked)
            beyond &= ~at
            p = index[tuple(dict(picked).get(m, 0) for m in range(n))]
            row = angles[p].tolist()
            rows.append({
                "measure": measure, "combination": label(rots, row), "angles": row,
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
    if measure.startswith(("volume", "stretch")):
        return f"{value:.2f}"
    if measure.startswith("trunk"):
        return f"{value * 1000:.1f} mm"
    return f"{value:.2%}" if not measure.startswith("see-through") else f"{value:.3%}"


def written(charts, log=print):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "map.json").write_text(json.dumps({f"{limb} {level}": c for (limb, level), c in charts.items()}, indent=1))
    lines = ["# The pose space", "", "Written by `pipeline space` (ADR 22). Shares of the random poses (space) and"
             " of the corners of the box (corners), both as far as a body gets there, that fail; values against the"
             " limits for poses.", ""]  # fmt: skip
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
    from . import blender, fixtures, render

    shots = tables.read(RIG / "shots.yaml")
    look = {"highlightColor": shots["highlight_color"], "roleColors": shots["role_colors"],
            "xrayOpacity": shots["xray_opacity"]}  # fmt: skip
    release = build.Release(rigged, rigged, light, [], {})
    motion = pose.Motion(rigged.skeleton, [])
    folder = OUT / "renders"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    shown = []
    for (limb, level), c in charts.items():
        drawn = set()
        for row in c["rows"]:
            if row["measure"] in drawn or len(drawn) == RENDERS:
                continue
            drawn.add(row["measure"])
            name = f"{limb}_{level}_{len(drawn)}"
            motion.poses[name] = spec(c["rotations"], row["angles"], rigged.skeleton)
            q, root = fixtures.shot_pose(rigged, [], motion, {"pose": name})
            centre, view = close_up(rigged, q, root, row["where"], LIMBS[limb][0])
            mode = "xray" if row["measure"].startswith("volume") else "normal"
            cells = fixtures.highlight_cells(rigged.instances, {"structures": [row["where"]]}, mode)
            shot = {"name": name, "pose": name, "mode": mode, "highlightCells": cells}
            view = (*view, tuple(centre), CLOSE, tuple(shots["size"]))
            shown += [(shot, variant, view) for variant in ("full", "lite")]
            row["render"] = f"renders/{name}.png"

    def picture(one, draw):
        shot, variant, view = one
        path = folder / f"{shot['name']}{'' if variant == 'full' else '_lite'}.png"
        draw((render.shot_layers(release, motion, shot, look, variant), path, view))

    with blender.drawing() as draw:
        parallel.tmap(partial(picture, draw=draw), shown)
    log(f"renders in {folder}")


def run(limbs=tuple(LIMBS), levels=LEVELS, samples=SAMPLES, blender=False, log=print):
    rigged, light = load()
    paths = stretch.model_paths(rigged)
    wanted = [(limb, level) for limb in limbs for level in levels]
    found = measured(rigged, paths, wanted, samples, log)
    charts = {}
    for part in wanted:
        f = found[part]
        summary, rows = charted(f["rotations"], f["angles"], f["towards"], f["values"], f["where"], samples)
        corners = cornered(f["rotations"], f["towards"]).sum()
        charts[part] = {"rotations": f["rotations"], "poses": len(f["angles"]), "corners": int(corners),
                        "samples": samples, "seconds": f["seconds"], "summary": summary, "rows": rows}  # fmt: skip
    if blender:
        renders(rigged, light, charts, log)
    written(charts, log)
    return charts
