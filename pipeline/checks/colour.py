import json

import numpy as np
from PIL import Image

from .. import catalog, contact, fixtures, metadata, placing, pose, rays, stretch
from ..paths import BUILD
from .files import _metadata
from .lengths import stretch_ratios

HIGHLIGHT_MIN = 0.002
ROLE_SHARE = (2 / 3, 1.5)
ROLE_SATURATION = 0.25
ROLE_VALUE = 32
ROLE_APART = 10.0
ROLE_SEEN = 0.001
CLEAN_OUT = 1e-4
OUTLINE_LIMIT = 0.96e-3


def highlight_fraction(pixels):
    r, g, b = (pixels[..., i].astype(int) for i in range(3))
    return float(((r > 90) & (r * 10 > g * 17) & (r * 10 > b * 17)).mean())


def check_highlights():
    spec = json.load(open(BUILD / "verify" / "shots.json"))
    seen, missing = 0, []
    for sources, shots in ((contact.SOURCES, spec["shots"]), (contact.LITE_SOURCES, spec["lite"])):
        for (title, folder), shot in ((source, shot) for source in sources for shot in shots):
            path = folder / f"{shot['name']}.png"
            if not shot["highlightCells"] or not path.exists():
                continue
            seen += 1
            if highlight_fraction(np.asarray(Image.open(path).convert("RGB"))) < HIGHLIGHT_MIN:
                missing.append(f"{shot['name']} in {title}")
    if not seen:
        return None, "no renders found"
    return not missing, f"missing in {', '.join(missing)}" if missing else f"shown in all {seen} highlighted renders"


def hues(pixels):
    c = np.asarray(pixels, float)
    high, low = c.max(-1), c.min(-1)
    span = np.maximum(high - low, 1e-9)
    r, g, b = np.moveaxis(c, -1, 0)
    hue = np.select([high == r, high == g], [(g - b) / span % 6, (b - r) / span + 2], (r - g) / span + 4) * 60
    return hue, (high - low) / np.maximum(high, 1e-9), high


def _hue_apart(a, b):
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def role_shares(pixels, colors, expected, highlight):
    refs = [(role, hue) for role, rgb in colors.items() for hue in hues(rgb)[0]]
    group = {role: {role} for role in colors}
    for a, hue_a in refs:
        for b, hue_b in refs:
            if group[a] is not group[b] and _hue_apart(hue_a, hue_b) < ROLE_APART:
                joined = group[a] | group[b]
                group.update(dict.fromkeys(joined, joined))
    hue, saturation, value = (x.ravel() for x in hues(pixels))
    nearest = _hue_apart(hue[:, None], np.array([h for _, h in refs] + [hues(highlight)[0]])).argmin(1)
    counts = np.bincount(nearest[(saturation >= ROLE_SATURATION) & (value >= ROLE_VALUE)], minlength=len(refs) + 1)
    out = {}
    groups = {tuple(r for r in fixtures.ROLES if r in g) for g in group.values()}
    for roles in sorted(groups, key=lambda g: fixtures.ROLES.index(g[0])):
        shown = sum(int(counts[k]) for k, (role, _) in enumerate(refs) if role in roles)
        out[roles] = (shown, sum(expected.get(role, 0) for role in roles))
    return out


def role_view(m, q, root, role_of_cell, shot, size, setup=(), joined=None):
    sk = m.skeleton
    if joined is None:
        V, J, W, F = rays.joined(m)
        cell = np.concatenate([layer.cell[layer.F[:, 0]] for layer in m.layers.values()]).astype(int)
    else:
        V, J, W, F, cell = joined
    P = pose.skin(V, J, W, pose.skin_matrices(sk, pose.world_matrices(sk, q, root)))
    for prop in setup:
        prop_V, prop_F = prop.mesh()
        P, F = np.concatenate([P, prop_V]), np.concatenate([F, prop_F + len(P)])
        cell = np.concatenate([cell, np.full(len(prop_F), -1)])
    face, behind = rays.first_hits(P, F, rays.looking(shot["view"]), shot["frame"]["height"] / size[1])
    seen, count = np.unique(cell[face[~behind]], return_counts=True)
    out = {}
    for c, n in zip(seen.tolist(), count.tolist()):
        if c in role_of_cell:
            out[role_of_cell[c]] = out.get(role_of_cell[c], 0) + n
    return out


def check_roles(release, motion, patches):
    spec = json.load(open(BUILD / "verify" / "shots.json"))
    instances = release.rigged.instances + release.lite.instances
    cell_of = {i.id: i.cell for i in instances}
    surfaces = catalog.surfaces([i.structure for i in instances])
    index = {role: {"light": (k,) * 3, "full": (k,) * 3} for k, role in enumerate(fixtures.ROLES)}
    width, height = spec["size"]
    shares, hidden, problems, shots, renders = [], {}, [], 0, 0
    models = (("full", contact.SOURCES, spec["shots"]), ("lite", contact.LITE_SOURCES, spec["lite"]))
    for variant, sources, listed in models:
        shown_m = release.model(variant)
        joined = (
            *rays.joined(shown_m),
            np.concatenate([la.cell[la.F[:, 0]] for la in shown_m.layers.values()]).astype(int),
        )
        for shot in listed:
            if not shot.get("roles"):
                continue
            lit = fixtures.painted(shot["highlightCells"], patches, cell_of, shot["mode"])
            painted = fixtures.role_paint(shot["roles"], index, patches, cell_of, surfaces)
            role_of_cell = {c: fixtures.ROLES[k[0]] for c, k in painted.items() if c not in lit}
            q, root = fixtures.shot_pose(release.rigged, release.clips, motion, shot)
            setup = motion.setups.get(shot.get("setup"), {}).values()
            expected = role_view(shown_m, q, root, role_of_cell, shot, (width, height), setup, joined=joined)
            colors = {role: [fixtures.role_color(spec["roleColors"], role, i) for i in sorted(set(by_id.values()))]
                      for role, by_id in shot["roles"].items()}  # fmt: skip
            shots += 1
            for title, folder in sources:
                path = folder / f"{shot['name']}.png"
                if not path.exists():
                    continue
                renders += 1
                pixels = np.asarray(Image.open(path).convert("RGB"))
                for roles, (shown, wanted) in role_shares(pixels, colors, expected, spec["highlightColor"]).items():
                    what = "+".join(roles)
                    if wanted < ROLE_SEEN * width * height:
                        hidden[f"{what} in {shot['name']}"] = wanted
                        continue
                    shares.append(shown / wanted)
                    if not ROLE_SHARE[0] <= shares[-1] <= ROLE_SHARE[1]:
                        problems.append(f"{shot['name']} in {title}: {what} {shares[-1]:.2f} of the pixels expected")
    if not renders:
        return None, "no renders found"
    detail = (
        f"{renders} renders of {shots} shots, {len(shares)} roles judged, each in {min(shares, default=0):.2f} to "
        f"{max(shares, default=0):.2f} of the pixels expected (limit {ROLE_SHARE[0]:.2f} to {ROLE_SHARE[1]:.2f}); "
        f"hidden from the view: {', '.join(f'{what} ({n} px)' for what, n in hidden.items()) or 'none'}"
    )
    return not problems, "; ".join(problems + [detail])


def clean_colourings(release, motion, log=print):
    meta, spec = _metadata(), json.load(open(BUILD / "verify" / "shots.json"))
    sk = release.rigged.skeleton
    names = {i.id for i in release.rigged.instances}
    instances = release.rigged.instances + [i for i in release.lite.instances if i.id not in names]
    cell_of = {i.id: i.cell for i in instances}
    surfaces = catalog.surfaces([i.structure for i in instances])
    listed, ramps = meta.get("patches", ()), spec["roleColors"]
    plain = np.full((catalog.PALETTE_CELLS, 3), 200.0)
    for layer in meta["layers"]:
        plain[layer["cells"][0] : layer["cells"][1] + 1] = layer["defaultColor"]

    def painted(colors):
        out = plain.copy()
        for cell, rgb in colors.items():
            out[cell] = rgb
        return out

    poses, clips = metadata.usage(instances, motion)
    frames = [(f"pose {name}", poses.get(name)) for name in motion.poses]
    frames += [
        (f"{c['name']} frame {f}", clips.get(c["name"])) for c in release.clips for f in range(len(c["rotations"]))
    ]
    paths = stretch.listed(sk, meta["structures"])
    series = {"poses": np.array([placing.place_pose(release.rigged, motion, name)[0] for name in motion.poses])}
    series |= {c["name"]: c["rotations"] for c in release.clips}
    ratios = np.concatenate(list(stretch_ratios(sk, paths, series, log).values()))
    order = {i.id: n for n, i in enumerate(release.rigged.instances)}
    out = []
    for (frame, use), by_path in zip(frames, ratios):
        ratio = dict(zip(paths, by_path))
        shown = sorted((sid for sid, r in ratio.items() if r >= stretch.STRETCHED), key=order.get)
        stretched = {"stretched": {sid: round(stretch.intensity(ratio[sid]), 4) for sid in shown}} if shown else {}
        both = {**use, **stretched} if use and stretched else {}
        for colouring, roles in (("in use", use), ("stretched", stretched), ("in use and stretched", both)):
            if roles:
                out.append((frame, colouring, painted(fixtures.role_paint(roles, ramps, listed, cell_of, surfaces))))
    for variant in ("shots", "lite"):
        for shot in spec[variant]:
            if shot["mode"] == "normal" and shot["highlightCells"]:
                frame = (f"pose {shot['pose']}" if shot["pose"] else f"{shot['clip']} frame "
                         f"{round(shot['time'] * pose.FPS)}" if shot["clip"] else "pose rest")  # fmt: skip
                lit = fixtures.painted(shot["highlightCells"], listed, cell_of, shot["mode"])
                out.append((frame, f"highlight of {shot['name']}", painted(dict.fromkeys(lit, spec["highlightColor"]))))
    return out


def clean_findings(regions, colourings, fronts):
    found = []
    for frame, colouring, colours in colourings:
        seen = np.unpackbits(fronts[frame], count=len(regions.cell)).astype(bool)
        found += [(name, frame, colouring, [a for a, faces in islands if seen[faces].any()],
                   float(regions.area[out[seen[out]]].sum()))
                  for name, (islands, out) in regions.judge(colours).items()]  # fmt: skip
    return found


def check_clean(regions, colourings, fronts):
    from .regions import ISLAND

    found = clean_findings(regions, colourings, fronts)
    bad = sorted((f for f in found if f[3] or f[4] > CLEAN_OUT), key=lambda f: (-len(f[3]), -f[4]))
    problems = [f"{name} in {frame}, {colouring}: " + ", ".join(
        ([f"{len(islands)} islands of {min(islands) * 1e4:.1f} to {max(islands) * 1e4:.1f} cm²"] if islands else [])
        + ([f"{out * 1e4:.1f} cm² sticking out"] if out > CLEAN_OUT else [])) for name, frame, colouring, islands, out
        in bad[:6]]  # fmt: skip
    worst = max(found, key=lambda f: f[4], default=("none", "", "", [], 0.0))
    detail = (
        f"{len({(f[1], f[2]) for f in found})} colourings show more than one colour in a structure, "
        f"{len({f[0] for f in found})} structures; {len(bad)} of {len(found)} judgements fail; most sticking out "
        f"{worst[4] * 1e4:.2f} cm² ({worst[0]} in {worst[1]}, {worst[2]}), limit {CLEAN_OUT * 1e4:g} cm²; islands "
        f"under {ISLAND * 1e4:g} cm² none"
    )
    return not bad, "; ".join(problems + [detail])


def check_outlines(m, variant, lattice):
    from .regions import outlines

    found = outlines(m, variant, lattice)
    strays = {s: float(np.sqrt(np.mean(stray**2))) for s, (stray, _) in found.items() if len(stray)}
    every = np.concatenate([stray for stray, _ in found.values()]) if strays else np.zeros(1)
    mean = float(np.sqrt(np.mean(every**2)))
    worst = max(strays, key=strays.get, default="none")
    detail = (
        f"{len(every) / 1000:.1f} m of outline in {len(found)} structures strays {mean * 1000:.3f} mm "
        f"(root mean square, limit {OUTLINE_LIMIT * 1000:g} mm), {every.max() * 1000:.1f} mm at most; "
        f"roughest on {worst} ({strays.get(worst, 0.0) * 1000:.2f} mm)"
    )
    return mean <= OUTLINE_LIMIT, detail
