"""The cover (ADR 44): in every pose and clip frame of the examples, drawn as an app draws them (INTEGRATION "Skin
and fat"), the skin shows nothing but its outside, and the fat its outside and the structures it does not hide where
it covers them at rest; and under raised arms the skin of armpit and flank shares the way and is lit as it lies."""

from functools import partial

import numpy as np

from .. import cover, drape, gpu, pose, rays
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


def check_raised(release):
    """What raised arms do to the skin (cover.drawn_out)."""
    skin, sk = release.cover.layers["skin"], release.cover.skeleton
    found = {name: cover.drawn_out(skin, drape.matrices(sk, spec)) for name, spec in RAISED.items()}
    parts, ok = [], True
    for k, (what, limit) in enumerate(RAISED_LIMITS.items()):
        worst = max(found, key=lambda name: found[name][k])
        ok &= found[worst][k] <= limit
        parts.append(f"{found[worst][k]:.2%} {what} ({worst}; limit {limit:.2%})")
    return ok, f"arms raised {len(RAISED)} ways: at most " + ", ".join(parts)
