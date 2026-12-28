"""Checks on the surfaces as seen: the lighter one closed, neither seen through, every cell and patch seen, and the
lighter surface following the full one."""

import json

import numpy as np

from .. import fixtures, native, parallel, pose, rays
from ..paths import BUILD, CARRIED
from . import TIE, keep_worst
from .body import _sampled, each_frame
from .files import _metadata

# share of the rays from outside that meet a face from behind first, in any authored pose or clip frame (ADR 13.7), from
# the directions an app views from (rays.VIEWED, ADR 36). Full: a hang with hips and knees drawn up looks right at
# 0.146 %, the shoulder blades turned up past their combined limit look wrong at 0.304 %
SEE_THROUGH = {"full": 0.0016, "lite": 0.004}
# the lighter surface follows the full one: in any pose or clip frame at most FOLLOW_SHARE of its vertices move
# more than FOLLOW metres towards or away from the full model's nearest vertex, against the rest pose
FOLLOW, FOLLOW_SHARE = 0.01, 0.01  # from the first build: 0.7 % (t_pose); set by the owner
FAR = 200  # vertices that may have moved most, whose change says which of the others are looked at


def closed_manifold(V, F):
    """Problems that keep a mesh, its vertices merged by position, from being one closed 2-manifold turned
    outwards, the welded vertex count and the volume."""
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
    # round every vertex its faces make one fan: the edges across from it join up into one ring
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
    """The lighter model is one closed 2-manifold, its copies at cell and patch borders merged."""
    V, _, _, F = rays.joined(m)
    problems, n, volume = closed_manifold(V, F)
    return not problems, "; ".join(problems) or (
        f"{len(F)} triangles on {n} vertices merged by position: one closed surface, {volume * 1000:.1f} litres"
    )


def see_through_frames(release, motion):
    """{kind: {name: local rotations}}: authored poses, every clip frame and the range sweeps."""
    return {
        "pose": {f"pose {name}": motion.local(name)[0] for name in motion.poses},
        "clip frame": {f"{c['name']} frame {f}": q for c in release.clips for f, q in enumerate(c["rotations"])},
        "range sweep": {f"sweep {name}": q for name, q in rays.sweeps(motion).items()},
    }


def see_through_place(m, q):
    """The structure whose faces the rays from outside (rays.VIEWED) meet from behind most often in one frame."""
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
    """Rays from outside on a grid of rays.STEP from the directions an app views from (rays.VIEWED) whose first face
    is met from behind (ADR 13.7, 36): at most SEE_THROUGH[variant] of them in any authored pose or clip frame; the
    range sweeps are reported only.

    counts: {frame: (met from behind, rays)}; kinds: {kind: [frame names]}; place: frame name -> the structure most
    met from behind there (see_through_place), named with a failure.
    """
    limit, problems, parts = SEE_THROUGH[variant], [], []
    for kind, names in kinds.items():
        share = {name: counts[name][0] / max(counts[name][1], 1) for name in names}
        frames = {}  # each pose and clip: its worst frame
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
    """Every cell of the lighter model and every listed patch of the variant has faces seen: met first from the
    front by rays from 14 directions at rest, or along the view of a shot in its pose (all shots, both models'),
    on a grid of rays.SEEN_STEP; or among `moving`, the faces the see-through rays met from the front in the
    authored poses, clip frames and range sweeps ("never seen" is judged over the range of motion, ADR 13).
    Every patch of the list is drawn, but for those the other body lacks on its lighter model (build.listed_patches).
    The pairs the patch list leaves out are named, as a note."""
    from .. import patches

    meta, shots = _metadata(), json.load(open(BUILD / "verify" / "shots.json"))
    m = release.model(variant)
    sk = m.skeleton
    V, J, W, F = rays.joined(m)
    F.flags.writeable = False  # the same in every shot (gpu.py)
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
    """A function of a stack of skin matrices (F, J, 4, 4), on the surfaces (pose.Surface) of the two models. Per
    frame: the share of the lighter vertices that moved more than FOLLOW towards or away from the full model's nearest
    vertex against the rest pose, the index of the vertex that moved most and how much."""
    from scipy.spatial import cKDTree

    rest, near = cKDTree(full.V).query(lite.V)
    order, place = native.beside(full.V), np.argsort(native.beside(lite.V))

    def looked(P, Q, asked):
        """Of these lighter vertices, the full model's vertex nearest to each and how much their distance changed."""
        nearest = native.nearest(P, order, Q[asked], np.inf, np.argsort(place[asked]), near[asked])
        return nearest, np.abs(np.linalg.norm(Q[asked] - P[nearest], axis=1) - rest[asked])

    def follows(stack):
        out = []
        for P, Q, matrices in zip(full.each(stack), lite.each(stack), stack):
            P = np.ascontiguousarray(P)
            # none lies farther off than the vertex nearest at rest does now: that rules most out
            most = np.maximum(np.linalg.norm(Q - P[near], axis=1) - rest, rest)
            far = np.sort(np.argpartition(most, -FAR)[-FAR:])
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
