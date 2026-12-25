"""The cover (ADR 44): in every pose and clip frame of the examples, drawn as an app draws them (INTEGRATION "Skin
and fat"), the skin shows nothing but its outside, and the fat its outside and the structures it does not hide where
it covers them at rest; and under raised arms the skin of armpit and flank shares the way and is lit as it lies."""

from functools import partial

import numpy as np
from scipy.sparse import csr_matrix

from .. import compact, cover, drape, gpu, pose, rays
from ..paths import BODIES, ROOT
from . import body, keep_worst

# share of the rays from the directions an app views from (rays.VIEWED) that meet the layer from behind or something
# that is not it first, the most of any pose or clip frame of the examples: the skin's is that of the see-through
LIMITS = {"skin": 0.0016, "fat": 0.012}


def _shown(P, F, counted, layer):
    """The share of the rays from an app's directions that meet a face `counted` marks first, or the first layer from
    behind; `layer`: the layer of each face."""
    met = list(gpu.looks(P, F, rays.DIRECTIONS[rays.VIEWED], rays.STEP))
    shown = sum(int((counted[face] | (behind & (layer[face] == 0))).sum()) for face, behind in met)
    return shown / max(sum(len(face) for face, _ in met), 1)


def shares(m, over, frames, patches=()):
    """What `cover.measure` gives, for many frames: they are posed in blocks and the rays of each are cast together
    (rays.casting)."""
    inner, fat = cover.drawn_under_fat(m, over, patches), cover._depots(over)
    rest = np.tile(np.eye(4), (len(m.skeleton.names), 1, 1))

    def surface(layers, bare):
        """The layers as one, of which the rays are not to meet the first from behind nor one of the others first, but
        where their faces are `bare` (cover.through)."""
        _, F, layer = cover._posed(layers, rest)
        F.flags.writeable = False  # the same in every frame (gpu.py)
        counted = layer > 0
        counted[counted] = ~bare
        arrays = (np.concatenate([getattr(la, a) for la in layers]) for a in ("V", "joints", "weights"))
        posed = pose.Skinned(m.skeleton, *arrays, layers[0].morphs)  # of the first, the cover's: only it has them
        return posed, F, partial(_shown, counted=counted, layer=layer)

    surfaces = {
        "skin": surface([over.layers["skin"]], np.zeros(0, bool)),
        "fat": surface([fat, *inner], cover.bare(fat, inner, m.skeleton)),
    }
    with rays.casting(surfaces, len(surfaces) * len(frames)) as cast:
        found = [body.each_frame(m.skeleton, list(frames.values()), partial(cast, name)) for name in surfaces]
    return dict(zip(frames, zip(*found)))


def check_cover(release, motion, values=None):
    frames = {f"pose {name}": (f"pose {name}", motion.local(name)[0]) for name in motion.poses}
    for clip in release.clips:
        for f, q in enumerate(clip["rotations"]):
            frames[f"{clip['name']} frame {f}"] = f"clip {clip['name']}", q
    posed = {where: q for where, (_, q) in frames.items()}
    measured = shares(release.full, release.cover, posed, release.patches["full"])
    for where, (example, _) in frames.items():
        for layer, share in zip(LIMITS, measured[where]):
            keep_worst(values, example, "full", f"cover_{layer}", share)
    parts, ok = [], True
    for i, (layer, limit) in enumerate(LIMITS.items()):
        worst = max(measured, key=lambda k: measured[k][i])
        share = measured[worst][i]
        ok &= share <= limit
        median = np.median([v[i] for v in measured.values()])
        parts.append(f"{layer} at most {share:.3%} ({worst}; limit {limit:.2%}), median {median:.3%}")
    return ok, f"{len(frames)} poses and frames, what shows of the " + "; ".join(parts)


# both arms raised, forwards and out to the side, to the end; sideways they have to turn out from about 120 degrees on
# (`arm_turn` in rig/limits.yaml)
ARMS = {
    " ".join(f"{rotation} {angle}" for rotation, angle in arm.items()): arm
    for arm in ({"flexion": 120}, {"flexion": 150}, {"flexion": 180}, {"abduction": 120},
                {"abduction": 150, "rotation": 45}, {"abduction": 170, "rotation": 55})
}  # fmt: skip
# shares: before a skin that stiffens as it stretches and is lit as a raised arm lays it (drape.STIFF, unfold.lit)
# 3.4, 0.45 and 1.07 % on him, 2.1, 0.23 and 0.95 on her; its inside showed on 0.12 % with the fit cut short (ROUNDS)
RAISED_LIMITS = {
    "of the skin over twice its length": 0.033,
    "over three times": 0.0019,
    "of what is seen lit over 60 degrees askew": 0.0085,
    "from its inside": 0.0005,
}


# and for the skin straight up over the easy range of the arm's turn, as people hold it, and hanging by the hands
RAISED = {name: {"upper_arm": arm} for name, arm in ARMS.items()} | {
    "flexion 178 rotation -50": {"upper_arm": {"flexion": 178, "rotation": -50}},
    "flexion 178 rotation -105": {"upper_arm": {"flexion": 178, "rotation": -105}},
    "hanging": {"upper_arm": {"flexion": 163, "abduction": 12, "rotation": -57}, "shoulder": {"elevation": 21}},
}


# cm2 of the skin within so many metres of a shoulder's centre that a pose may turn over: with 10 it looks whole, with
# 20 it is torn at the armpit
TURNED, ROUND = 12, 0.24


def turned_over(skin, skeleton):
    """A function that gives for skin matrices (F, J, 4, 4) how many cm2 of the skin round both shoulders lie inside
    out in each frame: faces that look the other way than the skin round them."""
    _, first, same = np.unique(skin.V, axis=0, return_index=True, return_inverse=True)  # as one beyond its colours
    centres = skeleton.positions[[skeleton.index("upper_arm" + side) for side in ("_r", "_l")]]
    near = (np.linalg.norm(skin.V[:, None] - centres, axis=2) < ROUND).any(axis=1)
    F = same.reshape(-1)[skin.F[near[skin.F].all(axis=1)].astype(np.int64)]
    at = csr_matrix((np.ones(F.size), F.ravel(), np.arange(len(F) + 1) * 3), shape=(len(F), len(first)))
    beside, corners = at.T.tocsr(), first[F]
    posed = pose.Skinned(skeleton, skin.V, skin.joints, skin.weights, skin.morphs)

    def area(P):
        a, b, c = P[corners].transpose(1, 0, 2)
        looks = np.cross(b - a, c - a) / 2
        round_ = looks
        for _ in range(4):
            round_ = at @ (beside @ round_)
        return 1e4 * np.linalg.norm(looks[(looks * round_).sum(axis=1) < 0], axis=1).sum()

    return lambda matrices: [area(P) for P in posed.each(matrices)]


def _moves(skeleton, key):
    """{clip and frame: local rotations} of the moves of motion/ on this body, as they were baked; none where that was
    on another skeleton than that of the `key` (metadata.skeleton_key), as in the viewer."""
    folder, out = ROOT / "motion" / ("" if skeleton.body == BODIES[0] else skeleton.body), {}
    if (folder / "skeleton.sha256").read_text().strip() != key:
        return out
    for path in sorted(folder.glob("*/*.json.deflate")):
        clip = compact.unpack(path.read_bytes())
        frames = np.tile(pose.IDENTITY, (clip["frames"], len(skeleton.names), 1))
        for joint, turns in clip["rotations"].items():
            frames[:, skeleton.index(joint)] = turns
        out |= {f"{clip['name']} frame {f}": q for f, q in enumerate(frames)}
    return out


def check_raised(release, motion, key):
    """What raised arms do to the skin (cover.drawn_out), and how much of it any pose and frame of the examples and of
    motion/ turns over round the shoulders (turned_over)."""
    skin, sk = release.cover.layers["skin"], release.cover.skeleton
    found = {name: cover.drawn_out(skin, drape.matrices(sk, spec)) for name, spec in RAISED.items()}
    parts, ok = [], True
    for k, (what, limit) in enumerate(RAISED_LIMITS.items()):
        worst = max(found, key=lambda name: found[name][k])
        ok &= found[worst][k] <= limit
        parts.append(f"{found[worst][k]:.2%} {what} ({worst}; limit {limit:.2%})")
    moves = _moves(sk, key)
    frames = {f"pose {name}": motion.local(name)[0] for name in motion.poses} | moves
    frames |= {f"{clip['name']} frame {f}": q for clip in release.clips for f, q in enumerate(clip["rotations"])}
    over = dict(zip(frames, body.each_frame(sk, list(frames.values()), turned_over(skin, sk))))
    worst = max(over, key=over.get)
    return ok and over[worst] <= TURNED, (
        f"arms raised {len(RAISED)} ways: at most " + ", ".join(parts) + f"; {len(frames)} poses and frames: at most "
        f"{over[worst]:.0f} cm2 round the shoulders turned over ({worst}; limit {TURNED})"
        + ("" if moves else "; the moves of motion/ left out, baked on another skeleton")
    )
