import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from skimage import measure as lines

from .. import closed, meshops, pose, rays
from . import raised
from .places import _across, _shaded, _unit

POSES = {
    "in a hang": raised.HANG,
    "in a hang, arms turned in": {
        "upper_arm": {"flexion": 155, "abduction": 5, "rotation": 25},
        "shoulder": {"elevation": 19},
    },
    "blades drawn up": raised.SHRUG,
    "arms overhead": {"upper_arm": {"flexion": 175}},
    "arms up at the sides": {"upper_arm": {"abduction": 150, "rotation": 45}},
    "blades drawn back": {"scapula": {"protraction": -15}},
    "blades drawn back and down": {
        "scapula": {"protraction": -14, "elevation": -8},
        "upper_arm": {"flexion": -14, "abduction": 29, "rotation": -22},
    },
}
VIEWS = {"azimuth": 180, "elevation": 0}, {"azimuth": 210, "elevation": 0}
STEP = 0.0015
NOTHING, OTHER, ARM, BONE, TRAPEZIUS, LATISSIMUS = range(6)
MUSCLES = {"trapezius": TRAPEZIUS, "latissimus": LATISSIMUS}
OF_THE_ARM = ("arm", "shoulders", "biceps", "triceps", "forearm_extensors", "forearm_flexors", "hand", "hand_muscles",
              "chest")  # fmt: skip
BELOW, ABOVE, PAST_THE_MIDDLE = 0.02, 0.09, 0.02
THROUGH = 0.04
SMOOTHED_MM, TRIMMED_MM, TURN_MM, ARC_MM = 4, 6, 20, 60
BROAD, REACH, STEEP = 0.008, 2.5, 2.2
SHEETS_APART, SHEET_AREA = 0.008, 0.0001
RIM = 3
OFF, TURNED = 0.0015, 25
LIMITS = {"over": 0.00002, "bare": 0.00008, "hollow": 0.010, "bent": 12, "rough": 0.0010, "uneven": 0.00015,
          "dark": 0.00005}  # fmt: skip
AGAINST_REST = "hollow", "bent", "rough", "uneven", "dark"
SAID = {"over": ("{value:.1f} cm2 of latissimus over trapezius", 1e4),
        "bare": ("{value:.1f} cm2 of the blade or what lies beneath bare round its lower corner", 1e4),
        "hollow": ("the edge of {of} hollow by {value:.0f} mm", 1e3),
        "bent": ("the edge of {of} turned back by {value:.0f} degrees within 2 cm", 1),
        "rough": ("the edge of {of} {value:.1f} mm off a smooth arc", 1e3),
        "uneven": ("{value:.1f} cm2 of {of} in pits or bumps", 1e4),
        "dark": ("{value:.1f} cm2 of {of} in folds", 1e4)}  # fmt: skip


class Picture:
    def __init__(self, P, F, kind, part, view):
        self.P, self.F = P, F
        self.axes = rays.across(rays.looking(view), STEP)
        i, j, depth, _, face = rays._laid(self.axes @ rays._corners(P, F), None, 0)
        self.low = np.array([i.min(), j.min()])
        at = tuple((k - low).astype(int) for k, low in zip((i, j), self.low))
        size, bits = tuple(k.max() + 1 for k in at), len(F).bit_length()

        def nearest(some, numbered):
            least = np.full(size, np.iinfo(np.int64).max)
            np.minimum.at(least, tuple(k[some] for k in at), numbered[some])
            return least

        first = nearest(slice(None), ((depth - depth.min()) << bits) + face)
        hit = first < np.iinfo(np.int64).max
        self.face = np.where(hit, first & ((1 << bits) - 1), -1)
        self.depth = np.where(hit, (first >> bits) * 1e-7, np.inf)
        self.cover = nearest(kind[face] == TRAPEZIUS, depth - depth.min()) * 1e-7
        self.kind, self.part = np.where(hit, kind[self.face], NOTHING), np.where(hit, part[self.face], -1)

    def place(self, point):
        return self.axes[:2] @ point - self.low

    def normals(self, N, mask):
        i, j = np.nonzero(mask)
        F = self.F[self.face[i, j]]
        q = self.P[F] @ self.axes[:2].T
        a, b, p = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0], np.stack([i, j], 1) + self.low - q[:, 0]
        area = _across(a, b)
        s, t = _across(p, b) / area, _across(a, p) / area
        shares = np.clip(np.stack([1 - s - t, s, t], 1), 0, 1)
        out = np.zeros((*mask.shape, 3))
        out[i, j] = _unit(np.einsum("nk,nkc->nc", shares, N[F]))
        return out


def _outline(mask):
    found = lines.find_contours(np.pad(mask, 1).astype(float), 0.5)
    return max(found, key=len)[:-1] - 1 if found else np.zeros((0, 2))


def _until(line, stop):
    return line[: np.argmax(stop)] if stop.any() else line


def _reversed(ring):
    return np.roll(ring[::-1], 1, axis=0)


def _edge_of_trapezius(picture, mask, root):
    ring = _outline(ndimage.binary_fill_holes(closed.largest(mask[None])[0]))
    if not len(ring):
        return ring
    ring = np.roll(ring, -np.argmin(ring[:, 0]), axis=0)
    ring = max(ring, _reversed(ring), key=lambda way: way[: len(way) // 6 + 1, 1].mean())
    return _until(ring, ring[:, 0] > picture.place(root)[0])


def _beside(picture, mask, ring):
    along = _unit(np.gradient(ndimage.gaussian_filter1d(ring, 1, axis=0, mode="wrap"), axis=0))
    out = np.stack([-along[:, 1], along[:, 0]], axis=1)

    def at(values, points):
        return values[tuple(np.clip(np.rint(points).astype(int).T, 0, np.array([mask.shape]).T - 1))]

    if at(mask, ring + out).mean() > at(mask, ring - out).mean():
        out = -out
    return at(picture.kind, ring + out), at(picture.depth, ring + out) - at(picture.depth, ring - out)


def _edge_of_latissimus(picture, mask):
    ring = _outline(closed.largest(mask[None])[0])
    if not len(ring):
        return ring
    beside, further = _beside(picture, mask, ring)
    covered = (beside == TRAPEZIUS) & (further < 0.001)
    covered = ndimage.binary_closing(np.tile(covered, 3), np.ones(5))[len(ring) : 2 * len(ring)]
    if covered.all() or not covered.any():
        return ring[:0]
    runs, _ = ndimage.label(np.roll(covered, -np.argmin(covered)))
    run = np.roll(runs == np.argmax(np.bincount(runs)[1:]) + 1, np.argmin(covered))
    top = np.flatnonzero(run)[np.argmax(ring[run, 0])]
    ring, beside, run = (np.roll(each, -top, axis=0) for each in (ring, beside, run))
    if run[1:6].mean() > 0.5:
        ring, beside = _reversed(ring), _reversed(beside)
    ends = ndimage.binary_opening(np.isin(beside, (NOTHING, ARM)), np.ones(3))
    return _until(ring, ends)


def _curve(line):
    line = line * STEP * 1000
    far = np.append(0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()) if len(line) else np.zeros(1)
    if far[-1] < TURN_MM + 2 * TRIMMED_MM + 10:
        return np.zeros((0, 2))
    even = np.stack([np.interp(np.arange(far[-1]), far, axis) for axis in line.T], axis=1)
    before, after = 2 * even[0] - even[4 * SMOOTHED_MM : 0 : -1], 2 * even[-1] - even[-2 : -4 * SMOOTHED_MM - 2 : -1]
    soft = ndimage.gaussian_filter1d(np.concatenate([before, even, after]), SMOOTHED_MM, axis=0)
    return soft[4 * SMOOTHED_MM + TRIMMED_MM : -4 * SMOOTHED_MM - TRIMMED_MM]


def _bends(curve):
    if not len(curve):
        return 0.0, 0.0
    along = np.gradient(curve, axis=0)
    heading = np.degrees(np.unwrap(np.arctan2(along[:, 0], along[:, 1])))
    turns = heading[TURN_MM:] - heading[:-TURN_MM]
    return max(turns.max(), 0.0), max(-turns.min(), 0.0)


def _off_an_arc(curve):
    if not len(curve):
        return 0.0
    size = min(ARC_MM, len(curve))
    arcs = np.linalg.qr(np.vander(np.linspace(-1, 1, size), 3))[0]
    parts = np.lib.stride_tricks.sliding_window_view(curve, size, axis=0).transpose(2, 0, 1).reshape(size, -1)
    off = (parts - arcs @ (arcs.T @ parts)).reshape(size, -1, 2)[2:-2]
    return np.linalg.norm(off, axis=2).max() / 1000


def _hollow(curve):
    if not len(curve):
        return 0.0
    inside = curve[[0, -1]] - [0, 1000]
    sides = ConvexHull(np.concatenate([curve, inside])).equations
    return max(-(curve @ sides[:, :2].T + sides[:, 2]).max(axis=1).min(), 0.0) / 1000


def _sheets(picture, mask):
    single = mask.copy()
    for axis in (0, 1):
        step = np.abs(np.diff(np.where(mask, picture.depth, 0.0), axis=axis)) > SHEETS_APART
        ahead, behind = ((slice(None),) * axis + (some,) for some in (slice(1, None), slice(None, -1)))
        single[ahead] &= ~step
        single[behind] &= ~step
    labels, _ = ndimage.label(single)
    for n, box in enumerate(ndimage.find_objects(labels), 1):
        sheet = labels[box] == n
        if sheet.sum() * STEP**2 > SHEET_AREA:
            yield box, sheet


def _off_the_broad_form(depth, sheet):
    size = BROAD / STEP
    x = np.arange(-round(REACH * size), round(REACH * size) + 1) / size
    weights = [np.exp(-(x**2) / 2) * x**p for p in range(5)]
    at = np.nonzero(sheet)
    held = np.where(sheet, depth - depth[at].mean(), 0.0)

    def round_about(values, p, q):
        rows = ndimage.correlate1d(values, weights[p], axis=0, mode="constant")
        return ndimage.correlate1d(rows, weights[q], axis=1, mode="constant")[at]

    terms = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    there = sheet.astype(float)
    moments = {(p, q): round_about(there, p, q) for p in range(5) for q in range(5 - p)}
    A = np.stack([np.stack([moments[a + c, b + d] for c, d in terms], -1) for a, b in terms], -2)
    A += 1e-6 * A[:, :1, :1] * np.eye(6)
    form = np.linalg.solve(A, np.stack([round_about(held, *term) for term in terms], -1)[..., None])[..., 0]
    slope = np.hypot(form[:, 1], form[:, 2]) / BROAD
    return np.where(slope < STEEP, np.abs(held[at] - form[:, 0]) / np.hypot(1, slope), 0.0)


def _turned(normals, sheet):
    around = [
        ndimage.gaussian_filter(n, BROAD / STEP, truncate=REACH, mode="constant") for n in normals.transpose(2, 0, 1)
    ]
    inner = ndimage.binary_erosion(sheet, iterations=RIM)
    turned = np.einsum("ij,ij->i", normals[inner], _unit(np.stack(around, axis=-1)[inner]))
    return np.degrees(np.arccos(np.clip(turned, -1, 1)))


def _surface(picture, N, mask):
    uneven = dark = 0
    normals = picture.normals(N, mask)
    for part in np.unique(picture.part[mask]):
        for box, sheet in _sheets(picture, mask & (picture.part == part)):
            uneven += (_off_the_broad_form(picture.depth[box], sheet) > OFF).sum()
            dark += (_turned(np.where(sheet[..., None], normals[box], 0), sheet) > TURNED).sum()
    return uneven * STEP**2, dark * STEP**2


def look(P, F, kind, part, corner, root, view):
    picture, N = Picture(P, F, kind, part, view), _shaded(P, F[np.isin(kind, list(MUSCLES.values()))])
    masks = {name: picture.kind == of for name, of in MUSCLES.items()}
    lies_over = masks["latissimus"] & (picture.cover - np.where(masks["latissimus"], picture.depth, 0) < THROUGH)
    i, j = np.nonzero(picture.kind == BONE)
    near = np.hypot(*(np.stack([i, j]) - picture.place(corner)[:, None])) * STEP < raised.ROUND_THE_CORNER
    aside = np.abs(P[F[picture.face[i, j]]].mean(axis=1)[:, 0]) > raised.SPINE
    found = {("over", ""): lies_over.sum() * STEP**2, ("bare", ""): (near & aside).sum() * STEP**2}
    edges = {
        "trapezius": _curve(_edge_of_trapezius(picture, masks["trapezius"], root)),
        "latissimus": _curve(_edge_of_latissimus(picture, masks["latissimus"])),
    }
    found["hollow", "trapezius"] = _hollow(edges["trapezius"])
    found["bent", "trapezius"] = _bends(edges["trapezius"])[1]
    found["bent", "latissimus"] = min(_bends(edges["latissimus"]))
    for name, edge in edges.items():
        found["rough", name] = _off_an_arc(edge)
        found["uneven", name], found["dark", name] = _surface(picture, N, masks[name])
    return found


class Back:
    def __init__(self, m):
        self.skeleton, layers = m.skeleton, [layer for name, layer in m.layers.items() if name != "shell"]
        self.V, self.joints, self.weights = (
            np.concatenate([getattr(layer, name) for layer in layers]) for name in ("V", "joints", "weights")
        )
        self.F = meshops.merge([(layer.V, layer.F.astype(np.int64)) for layer in layers])[1]
        self.part = np.concatenate([layer.cell[layer.F[:, 0]] for layer in layers]).astype(int)
        kinds = np.full(self.part.max() + 1, OTHER)
        for i in m.instances:
            name = i.structure.id
            if i.structure.group in OF_THE_ARM:
                kinds[i.cell] = ARM
            elif name in (*raised.BENEATH, "scapula"):
                kinds[i.cell] = BONE
            elif i.side == "r" and i.structure.group in ("traps", "lats"):
                kinds[i.cell] = {"traps": TRAPEZIUS, "lats": LATISSIMUS}[i.structure.group]
        self.kind = kinds[self.part]
        self.rest = self.seen({})

    def seen(self, spec):
        sk, matrices = self.skeleton, pose.matrices(self.skeleton, spec)
        P = pose.skin(self.V.astype(float), self.joints, self.weights, matrices)
        waist, top = (sk.positions[sk.index(name)][1] for name in ("spine_02", "acromion_r"))
        x, y = P[self.F, 0], P[self.F, 1]
        near = (y.max(axis=1) > waist - BELOW) & (y.min(axis=1) < top + ABOVE) & (x.min(axis=1) < PAST_THE_MIDDLE)
        corner, root = (
            (matrices[j] @ np.append(sk.positions[j], 1))[:3] for j in map(sk.index, ("blade_angle_r", "blade_root_r"))
        )
        return [look(P, self.F[near], self.kind[near], self.part[near], corner, root, view) for view in VIEWS]

    def measure(self, spec):
        return beyond(self.seen(spec), self.rest)


def beyond(views, rest):
    return {
        what: max(found[what] - (still[what] if what[0] in AGAINST_REST else 0) for found, still in zip(views, rest))
        for what in views[0]
    }


def check_edges(m):
    back = Back(m)
    found = {name: back.measure(spec) for name, spec in POSES.items()}
    parts, ok = [], True
    for what, (text, scale) in SAID.items():
        value, of, name = max((v, of, name) for name, seen in found.items() for (w, of), v in seen.items() if w == what)
        ok &= value <= LIMITS[what]
        parts.append(f"{text.format(of=of, value=value * scale)} ({name}; limit {LIMITS[what] * scale:g})")
    return bool(ok), f"the back in {len(POSES)} poses of the shoulders, beside rest: at most " + ", ".join(parts)
