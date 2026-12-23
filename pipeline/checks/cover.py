"""The cover (ADR 44): in every pose and clip frame of the examples, drawn as an app draws them (INTEGRATION "Skin
and fat"), the skin shows nothing but its outside, and the fat its outside and the structures it does not hide where
it covers them at rest; and under raised arms the skin of armpit and flank shares the way and is lit as it lies."""

from functools import partial

import numpy as np

from .. import cover, drape, gpu, limits, pose, rays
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
        return pose.Skinned(m.skeleton, *arrays), F, partial(_shown, counted=counted, layer=layer)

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


RAISED = ("abduction", "flexion")  # both arms out to the side and forwards, to 120 degrees and to the end of the range
RAISED_LIMITS = {  # shares, a tenth to a fifth over the worst of both bodies; before drape.STIFF and unfold.lit:
    "of the skin over twice its length": 0.033,  # 3.3 % of his
    "over three times": 0.0019,  # 0.45 % of his, 0.23 of hers
    "of what is seen lit over 60 degrees askew": 0.0055,  # 0.72 % of his, 0.71 of hers
}


def check_raised(release):
    """What raised arms do to the skin (cover.drawn_out)."""
    skin, sk = release.cover.layers["skin"], release.cover.skeleton
    ends = limits.load(sk)["upper_arm_r"]
    poses = {f"{way} {angle:g}": {way: angle} for way in RAISED for angle in (120.0, ends[way]["limit"][1])}
    found = {name: cover.drawn_out(skin, drape.matrices(sk, {"upper_arm": arm})) for name, arm in poses.items()}
    parts, ok = [], True
    for k, (what, limit) in enumerate(RAISED_LIMITS.items()):
        worst = max(found, key=lambda name: found[name][k])
        ok &= found[worst][k] <= limit
        parts.append(f"{found[worst][k]:.2%} {what} ({worst}; limit {limit:.2%})")
    return ok, f"arms raised {len(poses)} ways: at most " + ", ".join(parts)
