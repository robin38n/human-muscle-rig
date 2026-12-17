"""Checks on colour: highlights and roles visible in the renders, colours that read clean, outlines smooth."""

import json

import numpy as np
from PIL import Image

from .. import anchors, catalog, contact, fixtures, metadata, pose, rays, stretch
from ..paths import BUILD
from .files import _metadata
from .lengths import stretch_ratios

HIGHLIGHT_MIN = 0.002  # share of an image that must show the highlight colour when a shot highlights something
# roles in the shots (DESIGN §11): the pixels in a role's hue over those the shot's geometry expects it to cover,
# seen, in every render. Measured 0.89 to 1.11 in the first build (Blender's clipped light turns some amber yellow);
# a role left unpainted or painted in another's colour keeps only the blends at its borders, under 0.1
ROLE_SHARE = (2 / 3, 1.5)
ROLE_SATURATION = 0.25  # the role colours lie at 0.47 and above, the plain layers at 0.14 and below (bone 0.12)
ROLE_VALUE = 32  # of 255: darker pixels have no hue to tell
ROLE_APART = 10.0  # degrees of hue, twice the most a renderer shifts one (RealityKit's blue): closer roles count as one
ROLE_SEEN = 0.001  # share of the image a role must cover, seen, to be judged; less is hidden from the shot's view
# colours that read clean (DESIGN §19): per structure, colouring and frame, the seen faces that stick out of their
# region (patches.Regions.judge) may cover at most this much; islands none
CLEAN_OUT = 1e-4
# outlines inside a structure at the closest view (DESIGN §23): the share of their length that strays from the outline
# averaged along itself (patches.outlines) by more than 3 mm, a step, and by more than 5 mm, a spike. Measured: the full
# model cut along its borders 7.8 % and 0.31 %, along its edges as before 18 % and 3.8 %; the lighter model cut
# 6.1 % and 0.40 %, along its edges 17 % and 3.4 %
OUTLINE_STRAY = {"steps": 0.003, "spikes": 0.005}
OUTLINE_LIMITS = {"full": {"steps": 0.09, "spikes": 0.005}, "lite": {"steps": 0.07, "spikes": 0.006}}


def highlight_fraction(pixels):
    """Share of clearly red pixels in an RGB image (the shots highlight in red)."""
    r, g, b = (pixels[..., i].astype(int) for i in range(3))
    return float(((r > 90) & (r * 10 > g * 17) & (r * 10 > b * 17)).mean())


def check_highlights():
    """A shot that highlights something must show it, in every renderer and every mode, on both models."""
    spec = json.load(open(BUILD / "verify" / "shots.json"))
    seen, missing = 0, []
    for sources, shots in ((contact.SOURCES, spec["shots"]), (contact.LITE_SOURCES, spec.get("lite", ()))):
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
    """Hue (degrees), saturation and value (0-255) of sRGB pixels (..., 3). Shading that darkens a colour keeps its
    hue and saturation; a light that whitens it keeps its hue."""
    c = np.asarray(pixels, float)
    high, low = c.max(-1), c.min(-1)
    span = np.maximum(high - low, 1e-9)
    r, g, b = np.moveaxis(c, -1, 0)
    hue = np.select([high == r, high == g], [(g - b) / span % 6, (b - r) / span + 2], (r - g) / span + 4) * 60
    return hue, (high - low) / np.maximum(high, 1e-9), high


def _hue_apart(a, b):
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def role_shares(pixels, colors, expected, highlight):
    """{roles: (pixels shown in their colours, pixels expected)} of one render.

    A pixel counts for the role whose colour lies nearest to it in hue, where it is saturated enough to have one
    (ROLE_SATURATION) and not dark (ROLE_VALUE); the highlight colour competes. Roles with colours within ROLE_APART
    of each other cannot be told apart and count together: the activation roles meet in their light colour.
    colors: {role: [sRGB its structures are painted in]}; expected: {role: pixels}; highlight: sRGB.
    """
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
    """{role: pixels it covers, seen} in a shot: rays one pixel apart along the shot's view through the posed model
    and the props of `setup` (which hide, but have no role); the first face a ray meets from the front gives the role
    of its cell. role_of_cell: {cell: role}; size: (width, height) of the picture in pixels."""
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
    az, el = np.radians(shot["view"]["azimuth"]), np.radians(shot["view"]["elevation"])
    view = -np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    face, behind = rays.first_hits(P, F, view, shot["frame"]["height"] / size[1])
    seen, count = np.unique(cell[face[~behind]], return_counts=True)
    out = {}
    for c, n in zip(seen.tolist(), count.tolist()):
        if c in role_of_cell:
            out[role_of_cell[c]] = out.get(role_of_cell[c], 0) + n
    return out


def check_roles(release, motion, patches):
    """A shot that shows roles (`use`, `stretched`) shows each in its colour, in every renderer, on both models: in
    each render the pixels in a role's hue are ROLE_SHARE of those the shot's geometry expects it to cover, seen.
    A role that covers less than ROLE_SEEN of the picture is hidden from the shot's view and named, not judged.

    patches: the metadata's, which take roles by their rule as they do in the renders.
    """
    spec = json.load(open(BUILD / "verify" / "shots.json"))
    instances = release.rigged.instances + release.lite.instances
    cell_of = {i.id: i.cell for i in instances}
    surfaces = catalog.surfaces(list({i.structure.id: i.structure for i in instances}.values()))
    # each role's ramp one constant colour, its index: role_paint then tells which role a cell shows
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
            lit = fixtures.painted(shot["highlightCells"], patches, cell_of, shot["mode"])  # the highlight wins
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
    """[(frame, colouring, sRGB of every palette cell)] the viewer shows (DESIGN §19): in every authored pose and clip
    frame In use with its example data, Stretched with its own stretch and both together, and the highlights of the
    shots in the normal view (colouring `highlight of <shot>`, the lighter model's shots `lite`). Frames named as in
    `see_through_frames`."""
    meta, spec = _metadata(), json.load(open(BUILD / "verify" / "shots.json"))
    sk = release.rigged.skeleton
    names = {i.id for i in release.rigged.instances}
    instances = release.rigged.instances + [i for i in release.lite.instances if i.id not in names]  # hands and feet
    cell_of = {i.id: i.cell for i in instances}
    surfaces = catalog.surfaces(list({i.structure.id: i.structure for i in instances}.values()))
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
    series = {"poses": np.array([anchors.place_pose(release.rigged, motion, name)[0] for name in motion.poses])}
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
    """[(structure id, frame, colouring, areas of its islands seen, area of its faces seen that stick out)] where a
    structure shows more than one colour on the outside (`patches.Regions`) in one of the colourings. Seen: met first
    from the front by the see-through rays of the frame (fronts: {frame: packed bits})."""
    found = []
    for frame, colouring, colours in colourings:
        seen = np.unpackbits(fronts[frame], count=len(regions.cell)).astype(bool)
        found += [(name, frame, colouring, [a for a, faces in islands if seen[faces].any()],
                   float(regions.area[out[seen[out]]].sum()))
                  for name, (islands, out) in regions.judge(colours).items()]  # fmt: skip
    return found


def check_clean(regions, colourings, fronts):
    """Colours read clean (DESIGN §19): wherever a structure shows more than one colour on the outside, seen in an
    authored pose or clip frame as the viewer paints it (`clean_colourings`, `clean_findings`), it shows no island
    and its faces that stick out of their region cover at most CLEAN_OUT. Worst first."""
    from .. import patches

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
        f"under {patches.ISLAND * 1e4:g} cm² none"
    )
    return not bad, "; ".join(problems + [detail])


def check_outlines(m, variant, lattice):
    """Outlines inside a structure read smooth at the closest view (DESIGN §23): of the borders between its cells on the
    outside, at most OUTLINE_LIMITS of the length strays by more than OUTLINE_STRAY from the border averaged along
    itself (`patches.outlines`)."""
    from .. import patches

    found = patches.outlines(m, variant, lattice)
    stray = np.concatenate([s for s, _ in found.values()]) if found else np.zeros(0)
    shares = {kind: float((stray > d).mean()) if len(stray) else 0.0 for kind, d in OUTLINE_STRAY.items()}
    limits = OUTLINE_LIMITS[variant]
    worst = max(found, key=lambda s: (found[s][0] > OUTLINE_STRAY["spikes"]).sum(), default="none")
    kinds = ", ".join(
        f"{kind} (over {OUTLINE_STRAY[kind] * 1000:g} mm) {shares[kind]:.2%} (limit {limits[kind] * 100:g}%)"
        for kind in OUTLINE_STRAY
    )
    detail = (
        f"{len(stray) / 1000:.1f} m of outline in {len(found)} structures; {kinds}; most strays "
        f"{stray.max(initial=0) * 1000:.1f} mm, most spikes on {worst}"
    )
    return all(shares[k] <= limits[k] for k in limits), detail
