"""The cover (ADR 44): in every pose and clip frame of the examples, drawn as an app draws them (INTEGRATION "Skin
and fat"), the skin shows nothing but its outside, and the fat its outside and the structures it does not hide where
it covers them at rest."""

import numpy as np

from .. import cover

# share of the rays from the directions an app views from (rays.VIEWED) that meet the layer from behind or something
# that is not it first: the most of any pose or clip frame of the examples, set on a measurement and its renders
LIMITS = {"skin": 0.03, "fat": 0.04}


def check_cover(release, motion):
    m, over = release.full, release.cover
    if over is None:
        return None, "no cover"
    frames = {f"pose {name}": motion.local(name)[0] for name in motion.poses}
    for clip in release.clips:
        frames |= {f"{clip['name']} frame {f}": q for f, q in enumerate(clip["rotations"])}
    measured = cover.measure(m, over, frames, release.patches["full"])
    parts, ok = [], True
    for i, layer in enumerate(("skin", "fat")):
        worst = max(measured, key=lambda k: measured[k][i])
        share = measured[worst][i]
        ok &= share <= LIMITS[layer]
        median = np.median([v[i] for v in measured.values()])
        parts.append(f"{layer} at most {share:.3%} ({worst}; limit {LIMITS[layer]:.0%}), median {median:.3%}")
    return ok, f"{len(frames)} poses and frames, what shows of the " + "; ".join(parts)
