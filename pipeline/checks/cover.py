"""The cover (ADR 44): in every pose and clip frame of the examples, drawn as an app draws them (INTEGRATION "Skin
and fat"), the skin shows nothing but its outside, and the fat its outside and the structures it does not hide where
it covers them at rest."""

import numpy as np

from .. import cover, gpu, pose, rays
from . import body

# share of the rays from the directions an app views from (rays.VIEWED) that meet the layer from behind or something
# that is not it first: the most of any pose or clip frame of the examples, set on a measurement and its renders
LIMITS = {"skin": 0.03, "fat": 0.04}


def on_card(m, over, frames, patches=()):
    """What `cover.measure` gives, for a machine with a graphics card: it casts all directions of a frame at once
    (gpu.looks), and the frames are posed in blocks."""
    inner, fat = cover.drawn_under_fat(m, over, patches), cover._depots(over)
    rest = np.tile(np.eye(4), (len(m.skeleton.names), 1, 1))

    def shares(layers, bare):
        """By frame the share of the rays that meet the first of `layers` from behind or one of the others first,
        whose faces `bare` do not count (cover.through)."""
        _, F, layer = cover._posed(layers, rest)
        counted = layer > 0
        counted[counted] = ~bare
        drawn = pose.Skinned(
            m.skeleton, *(np.concatenate([getattr(la, a) for la in layers]) for a in ("V", "joints", "weights"))
        )

        def cast(stack):
            out = []
            for P in drawn.each(stack):
                met = gpu.looks(P, F, rays.DIRECTIONS[rays.VIEWED], rays.STEP)
                shown = sum(int((counted[face] | (behind & (layer[face] == 0))).sum()) for face, behind in met)
                out.append(shown / max(sum(len(face) for face, _ in met), 1))
            return out

        return body.each_frame(m.skeleton, list(frames.values()), cast)

    skin = shares([over.layers["skin"]], np.zeros(0, bool))
    return dict(zip(frames, zip(skin, shares([fat, *inner], cover.bare(fat, inner, m.skeleton)))))


def check_cover(release, motion):
    m, over = release.full, release.cover
    if over is None:
        return None, "no cover"
    frames = {f"pose {name}": motion.local(name)[0] for name in motion.poses}
    for clip in release.clips:
        frames |= {f"{clip['name']} frame {f}": q for f, q in enumerate(clip["rotations"])}
    measured = (on_card if gpu.card() else cover.measure)(m, over, frames, release.patches["full"])
    parts, ok = [], True
    for i, layer in enumerate(("skin", "fat")):
        worst = max(measured, key=lambda k: measured[k][i])
        share = measured[worst][i]
        ok &= share <= LIMITS[layer]
        median = np.median([v[i] for v in measured.values()])
        parts.append(f"{layer} at most {share:.3%} ({worst}; limit {LIMITS[layer]:.0%}), median {median:.3%}")
    return ok, f"{len(frames)} poses and frames, what shows of the " + "; ".join(parts)
