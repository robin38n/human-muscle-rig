"""Checks on the surfaces as seen: the lighter one closed, neither seen through, every cell and patch seen, and the
lighter surface following the full one."""

import copy
import json

import numpy as np

from .. import fixtures, graph, parallel, pose, rays
from ..paths import BUILD
from . import keep_worst
from .files import _metadata

SEE_THROUGH = 0.0016


def closed_manifold(V, F):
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
    fans, used = graph.parts(len(nodes), index[: len(corner)], index[len(corner) :])[0], len(np.unique(F))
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
    *_, F = rays.joined(m)
    P = rays.placed(m, pose.skin_matrices(sk, pose.world_matrices(sk, q)))
    cell = np.concatenate([layer.cell[layer.F[:, 0]] for layer in m.layers.values()]).astype(int)
    met = [face[behind] for face, behind in rays.looks(P, F, rays.DIRECTIONS[rays.VIEWED], rays.STEP)]
    cells = cell[np.concatenate(met)]
    if not len(cells):
        return "nowhere"
    names = {i.cell: i.id for i in m.instances}
    most = int(np.bincount(cells).argmax())
    return names.get(most, f"cell {most}")


def check_see_through(counts, kinds, place=None, values=None):
    problems, parts = [], []
    for kind, names in kinds.items():
        share = {name: counts[name][0] / max(counts[name][1], 1) for name in names}
        frames = {}
        for name in names if kind != "range sweep" else ():
            example = name if kind == "pose" else f"clip {name.rsplit(' frame ', 1)[0]}"
            keep_worst(values, example, "see_through", share[name])
            if example not in frames or share[name] > share[frames[example]]:
                frames[example] = name
        worst = max(share, key=share.get)
        total = sum(counts[name][0] for name in names) / max(sum(counts[name][1] for name in names), 1)
        for name in sorted(frames.values(), key=share.get, reverse=True):
            if share[name] > SEE_THROUGH:
                at = f", most on {place(name)}" if place else ""
                problems.append(f"{name}: {share[name]:.3%} of the rays (limit {SEE_THROUGH:.2%}){at}")
        parts.append(f"{len(names)} {kind}s at most {share[worst]:.3%} ({worst}), {total:.3%} of all rays")
    return not problems, "; ".join(problems + parts) + " (sweeps not limited)"


def check_seen(release, motion, lattice, moving):
    from .. import patches

    meta, shots = _metadata(), json.load(open(BUILD / "verify" / "shots.json"))
    m = release.full
    sk = m.skeleton
    V, *_, F = rays.joined(m)
    F.flags.writeable = False  # the same in every shot (gpu.py)
    cell = np.concatenate([layer.cell[layer.F[:, 0]] for layer in m.layers.values()]).astype(int)
    seen = rays.seen(V, F)
    shot_tasks = []
    for shot in shots["shots"]:
        q, root = fixtures.shot_pose(release.rigged, release.clips, motion, shot)
        shot_tasks.append((q, root, rays.looking(shot["view"])))

    def _shot_seen(task):
        q, root, view = task
        P = rays.placed(m, pose.skin_matrices(sk, pose.world_matrices(sk, q, root)))
        return rays.seen(P, F, [view])

    for mask in parallel.tmap(_shot_seen, shot_tasks):
        seen |= mask
    listed = {p["cell"]: f"{p['covering']} over {'+'.join(p['deep'])}" for p in meta.get("patches", ())
              if "full" in p["variants"]}  # fmt: skip
    named = {c.cell + left: f"{c.structure} over {'+'.join(e.deep)}" for e in patches.load() for c in e.covering
             if "full" in c.variants for left in (0, 1)}  # fmt: skip
    lacking, wanted = sorted(set(named) - set(listed)), set(listed)
    name = {s["cell"]: s["id"] for s in meta["structures"]} | listed
    shot_seen = set(np.unique(cell[seen]).tolist())
    seen |= moving
    unseen = [name.get(c, f"cell {c}") for c in sorted(wanted - set(np.unique(cell[seen]).tolist()))]
    later = len(wanted - shot_seen) - len(unseen)
    found = patches.unlisted(m, "full", lattice=lattice)
    note = ", ".join(f"{p['covering'][:-2]} over {'+'.join(d[:-2] for d in p['deep'])} {p['faces']}"
                     for p in found if p["covering"].endswith("_r"))  # fmt: skip
    what = f"{len(wanted) - len(unseen)} of {len(wanted)} listed patches"
    detail = (f"{what} seen at rest or in {len(shot_tasks)} shots, {later} of them only in poses, clip frames or range "
              f"sweeps; unlisted pairs, not drawn (right side): {note or 'none'}")  # fmt: skip
    problems = [f"not drawn: {', '.join(dict.fromkeys(named[c] for c in lacking))}"] if lacking else []
    problems += [f"never seen: {', '.join(unseen)}"] if unseen else []
    return not problems, "; ".join(problems + [detail])


def follower(full, lite):
    """A function of a stack of skin matrices (F, J, 4, 4), on the surfaces (pose.Surface) of the two models. Per
    frame: the share of the lighter vertices that moved more than FOLLOW towards or away from the full model's nearest
    vertex against the rest pose, the index of the vertex that moved most and how much. The lighter model has the full
    one's weights and none of its shapes (forms.py), so it is asked beside what the weights alone do."""
    from scipy.spatial import cKDTree

    full = copy.copy(full)
    full.shaped = ()
    rest, near = cKDTree(full.V).query(lite.V)
    order, place = native.beside(full.V), np.argsort(native.beside(lite.V))

    def looked(P, Q, asked):
        """Of these lighter vertices, the full model's vertex nearest to each and how much their distance changed."""
        nearest = native.nearest(P, order, Q[asked], np.inf, np.argsort(place[asked]), near[asked])
        return nearest, np.abs(np.linalg.norm(Q[asked] - P[nearest], axis=1) - rest[asked])

    def follows(stack):
        out = []
        for P, Q, matrices in zip(full.each(stack), lite.each(stack), stack):
            # none lies farther off than the vertex nearest at rest does now: that rules most out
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
    """The lighter surface follows the full model's: each lighter vertex keeps its distance from the nearest
    vertex of the full model, posed as at rest (sampled clip frames and every pose)."""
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
