import json

import numpy as np

from .. import fixtures, native, parallel, pose, rays
from ..paths import BUILD, CARRIED
from . import TIE, keep_worst
from .body import _sampled, each_frame
from .files import _metadata

SEE_THROUGH = {"full": 0.0016, "lite": 0.004}
FOLLOW, FOLLOW_SHARE = 0.01, 0.01
FAR = 200


def closed_manifold(V, F):
    from scipy import sparse
    from scipy.sparse import csgraph

    from .. import meshops

    V, F = meshops.weld(np.asarray(V, np.float64), np.asarray(F, np.int64))
    problems = []
    boundary, non_manifold = meshops.edge_stats(F)
    if boundary or non_manifold:
        problems.append(f"{boundary} open and {non_manifold} non-manifold edges")
    directed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    if len(np.unique(directed, axis=0)) < len(directed):
        problems.append("faces turned against their neighbours")
    n, corner = len(V), F.ravel()
    ends = np.concatenate([corner * n + np.roll(F, -1, axis=1).ravel(), corner * n + np.roll(F, -2, axis=1).ravel()])
    nodes, index = np.unique(ends, return_inverse=True)
    ring = sparse.coo_matrix((np.ones(len(corner)), (index[: len(corner)], index[len(corner) :])), (len(nodes),) * 2)
    fans, used = csgraph.connected_components(ring, directed=False)[0], len(np.unique(F))
    if fans != used:
        problems.append(f"{fans - used} vertices where the faces meet in more than one fan")
    if (pieces := len(np.unique(meshops.components(F, n)))) != 1:
        problems.append(f"{pieces} separate pieces")
    if (volume := meshops.volume(V, F)) <= 0:
        problems.append("turned inwards")
    return problems, n, volume


def check_closed(m):
    V, _, _, F = rays.joined(m)
    problems, n, volume = closed_manifold(V, F)
    return not problems, "; ".join(problems) or (
        f"{len(F)} triangles on {n} vertices merged by position: one closed surface, {volume * 1000:.1f} litres"
    )


def see_through_frames(release, motion):
    return {
        "pose": {f"pose {name}": motion.local(name)[0] for name in motion.poses},
        "clip frame": {f"{c['name']} frame {f}": q for c in release.clips for f, q in enumerate(c["rotations"])},
        "range sweep": {f"sweep {name}": q for name, q in rays.sweeps(motion).items()},
    }


def see_through_place(m, q):
    sk = m.skeleton
    V, J, W, F = rays.joined(m)
    P = pose.skin(V, J, W, pose.skin_matrices(sk, pose.world_matrices(sk, q)))
    cell = np.concatenate([layer.cell[layer.F[:, 0]] for layer in m.layers.values()]).astype(int)
    met = [face[behind] for face, behind in rays.looks(P, F, rays.DIRECTIONS[rays.VIEWED], rays.STEP)]
    cells = cell[np.concatenate(met)]
    if not len(cells):
        return "nowhere"
    names = {i.cell: i.id for i in m.instances}
    most = int(np.bincount(cells).argmax())
    return names.get(most, f"cell {most}")


def check_see_through(counts, kinds, variant, place=None, values=None):
    limit, problems, parts = SEE_THROUGH[variant], [], []
    for kind, names in kinds.items():
        share = {name: counts[name][0] / max(counts[name][1], 1) for name in names}
        frames = {}
        for name in names if kind != "range sweep" else ():
            example = name if kind == "pose" else f"clip {name.rsplit(' frame ', 1)[0]}"
            keep_worst(values, example, variant, "see_through", share[name])
            if example not in frames or share[name] > share[frames[example]]:
                frames[example] = name
        worst = max(share, key=share.get)
        total = sum(counts[name][0] for name in names) / max(sum(counts[name][1] for name in names), 1)
        for name in sorted(frames.values(), key=share.get, reverse=True):
            if share[name] > limit:
                at = f", most on {place(name)}" if place else ""
                problems.append(f"{name}: {share[name]:.3%} of the rays (limit {limit:.2%}){at}")
        parts.append(f"{len(names)} {kind}s at most {share[worst]:.3%} ({worst}), {total:.3%} of all rays")
    return not problems, "; ".join(problems + parts) + " (sweeps not limited)"


def check_seen(release, variant, motion, lattice, moving):
    from .. import patches

    meta, shots = _metadata(), json.load(open(BUILD / "verify" / "shots.json"))
    m = release.model(variant)
    sk = m.skeleton
    V, J, W, F = rays.joined(m)
    F.flags.writeable = False
    cell = np.concatenate([layer.cell[layer.F[:, 0]] for layer in m.layers.values()]).astype(int)
    seen = rays.seen(V, F)
    shown = shots["shots"] + shots["lite"]
    shot_tasks = []
    for shot in shown:
        q, root = fixtures.shot_pose(release.rigged, release.clips, motion, shot)
        shot_tasks.append((q, root, rays.looking(shot["view"])))

    def _shot_seen(task):
        q, root, view = task
        P = pose.skin(V, J, W, pose.skin_matrices(sk, pose.world_matrices(sk, q, root)))
        return rays.seen(P, F, [view])

    for mask in parallel.tmap(_shot_seen, shot_tasks):
        seen |= mask
    listed = {p["cell"]: f"{p['covering']} over {'+'.join(p['deep'])}" for p in meta.get("patches", ())
              if variant in p["variants"]}  # fmt: skip
    named = {c.cell + left: f"{c.structure} over {'+'.join(e.deep)}" for e in patches.load() for c in e.covering
             if variant in c.variants for left in (0, 1)}  # fmt: skip
    lacking = sorted(set(named) - set(listed)) if variant == "full" or not CARRIED else ()
    wanted = set(listed) | (set(np.unique(cell).tolist()) if variant == "lite" else set())
    name = {s["cell"]: s["id"] for s in meta["structures"]} | listed
    shot_seen = set(np.unique(cell[seen]).tolist())
    seen |= moving
    unseen = [name.get(c, f"cell {c}") for c in sorted(wanted - set(np.unique(cell[seen]).tolist()))]
    later = len(wanted - shot_seen) - len(unseen)
    found = patches.unlisted(m, variant, lattice=lattice)
    note = ", ".join(f"{p['covering'][:-2]} over {'+'.join(d[:-2] for d in p['deep'])} {p['faces']}"
                     for p in found if p["covering"].endswith("_r"))  # fmt: skip
    what = f"{len(wanted) - len(unseen)} of {len(wanted)} {'cells' if variant == 'lite' else 'listed patches'}"
    detail = (f"{what} seen at rest or in {len(shown)} shots, {later} of them only in poses, clip frames or range "
              f"sweeps; unlisted pairs, not drawn (right side): {note or 'none'}")  # fmt: skip
    problems = [f"not drawn: {', '.join(dict.fromkeys(named[c] for c in lacking))}"] if lacking else []
    problems += [f"never seen: {', '.join(unseen)}"] if unseen else []
    return not problems, "; ".join(problems + [detail])


def follower(full, lite):
    from scipy.spatial import cKDTree

    rest, near = cKDTree(full.V).query(lite.V)
    order, place = native.beside(full.V), np.argsort(native.beside(lite.V))

    def looked(P, Q, asked):
        nearest = native.nearest(P, order, Q[asked], np.inf, np.argsort(place[asked]), near[asked])
        return nearest, np.abs(np.linalg.norm(Q[asked] - P[nearest], axis=1) - rest[asked])

    def follows(stack):
        out = []
        for P, Q, matrices in zip(full.each(stack), lite.each(stack), stack):
            most = np.maximum(np.linalg.norm(Q - P[near], axis=1) - rest, rest)
            far = np.sort(np.argpartition(most, -min(FAR, len(most)))[-FAR:])
            asked = np.flatnonzero(most > min(FOLLOW, looked(P, Q, far)[1].max()) - 2 * TIE)
            nearest, change = looked(P, Q, asked)
            top = np.flatnonzero(change >= change.max() - TIE)
            alone = cKDTree(full.skinned(nearest[top], matrices)).query(lite.skinned(asked[top], matrices))[0]
            change[top] = np.abs(alone - rest[asked[top]])
            k = int(change.argmax())
            out.append((float((change > FOLLOW).sum() / len(Q)), int(asked[k]), float(change[k])))
        return out

    return follows


def check_follows(full, lite, clips, motion, values=None, follows=None):
    cell = np.concatenate([layer.cell for layer in lite.layers.values()])
    name = {i.cell: i.id for i in lite.instances}
    follows = follows or follower(pose.Surface(full), pose.Surface(lite))
    frames = _sampled(clips, motion)
    share, most = (0.0, ""), (0.0, "")
    found = each_frame(full.skeleton, [q for *_, q in frames], follows)
    for (_, example, where, _), (off, k, change) in zip(frames, found):
        keep_worst(values, example, "lite", "follow", off)
        if off > share[0]:
            share = (off, where)
        if change > most[0]:
            most = (change, f"{name.get(int(cell[k]), 'a patch')} in {where}")
    ok = share[0] <= FOLLOW_SHARE
    return ok, (
        f"{len(frames)} poses and frames; at most {share[0]:.2%} of the vertices move over {FOLLOW * 1000:g} mm "
        f"towards or away from the full model ({share[1]}; limit {FOLLOW_SHARE:.1%}), "
        f"the most {most[0] * 1000:.1f} mm ({most[1]})"
    )
