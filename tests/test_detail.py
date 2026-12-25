"""The finer skin of head, hands and feet (detail.py): what catalog/skin.yaml asks for, the marks of eyes, lips, brows
and nails, and where there is no fat."""

import functools
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

from pipeline import bp3d, catalog, cover_fat, cover_skin, detail, eyes, lattice, lids, meshops, solids, voxel
from pipeline.paths import BODIES, build_of

from .shapes import box, needs_source, with_blender

MARKS = ("lips", "eyebrows", "nails", "eye_front", "iris_front", "pupil_front")
FRONT = eyes.spec()["front"]

built = pytest.mark.skipif(not (build_of("male") / "meshes.npz").exists(), reason="build the geometry first")


def _over_eye(r, off=lids.OVER_EYE, up=0.0):
    """Points of the skin before the right eye: `off` before it, r metres outwards from its axis and `up` upwards."""
    r = np.atleast_1d(np.asarray(r, float))
    P = np.stack([r, np.full(len(r), up), np.zeros(len(r))], axis=1)
    P[:, 2] = eyes.surface(np.hypot(r, up)) - FRONT[2] + off
    return lids.back(P)


# ------------------------------------------------------------------------------- on made-up shapes


def test_the_axes_of_a_nail_stand_square_to_each_other():
    across, up, along = axes = detail._axes((0, -2, 1), (0, 1, 1))
    assert np.allclose(axes @ axes.T, np.eye(3))
    assert np.allclose(along, np.array([0, -2, 1]) / np.sqrt(5)) and up @ [0, 1, 1] > 0 and np.allclose(up[0], 0)
    assert abs(across[0]) == pytest.approx(1)


def _padded_as_asked(asked):
    grid = solids.lattice([-0.022, -0.004, -0.008], [0.008, 0.012, 0.008])
    flat = np.broadcast_to(solids.coords(grid)[1], grid.shape)  # skin up to y = 0
    field = detail.padded(flat, grid, [(*box((-0.007, 0.003, -0.007), (0.007, 0.004, 0.007)), asked)])

    def end(x):
        column = field[np.searchsorted(grid.centers(0), x), :, grid.shape[2] // 2]
        last = np.flatnonzero(column < 0).max()
        return np.interp(0, column[last : last + 2], grid.centers(1)[last : last + 2])

    assert end(-0.02) == pytest.approx(0, abs=1e-5)
    assert end(0) == pytest.approx(0.004 + asked, abs=0.00005)


@with_blender
def test_the_skin_keeps_as_far_off_a_sheet_that_stands_out_of_it_as_asked():
    for asked in (0.0004, 0.0006, 0.0014, 0.002):
        _padded_as_asked(asked)


@with_blender
def test_the_skin_does_not_reach_across_a_gap_between_two_digits():
    grid = solids.lattice([-0.012, -0.012, -0.003], [0.012, 0.012, 0.003])
    x = solids.coords(grid)
    digits = [np.hypot(x[0] - side * 0.0068, x[1]) - 0.006 for side in (-1, 1)]  # 1.6 mm apart, as toes are
    field = np.broadcast_to(np.minimum(*digits), grid.shape)
    bones = [box((side * 0.0068 - 0.002, -0.002, -0.004), (side * 0.0068 + 0.002, 0.002, 0.004)) for side in (-1, 1)]
    field = detail.padded(field, grid, [(*bone, 0.0015) for bone in bones])
    assert ndimage.label(field < 0)[1] == 2


def test_the_webs_lie_at_their_share_of_the_first_phalanx():
    digits = {f"PP{d}": (np.array([0.01 * d, 0, 0]), np.array([0.01 * d, 0, 0.03]), 0, 0) for d in range(1, 6)}
    ahead = detail.before_webs([0.0, 0.0, 0.025], digits)
    assert np.allclose(ahead, 0.025 - detail.spec()["foot"]["web"] * 0.03)


# ------------------------------------------------------------------------------- what the file asks for


def test_the_skin_keeps_off_structures_that_there_are():
    full = {s.id for s in catalog.load() if "full" in s.variants and s.layer not in catalog.COVER}
    clear = detail.spec()["clear"]
    assert clear.keys() == set(detail.PARTS) == detail.spec()["cuts"].keys()
    for part, given in clear.items():
        assert full >= given.keys() - {"rest"}, part  # another name would be passed over
        assert all(v is None or 0.3 <= v <= given["rest"] for v in given.values()), part


@built
def test_each_structure_gets_the_distance_written_for_it():
    ids = ("temporalis", "tarsal_plates", "extraocular_muscles", "auricle", "eyeball", "hand_bones", "tibia")
    structures = {s.id: s for s in catalog.load()}
    meshes, layers = lattice.load_meshes(), {}
    for sid in ids:
        V, F = meshops.merge([(V, F) for _, V, F in meshes[sid]])
        layers[sid] = SimpleNamespace(V=V, F=F, cell=np.full(len(V), structures[sid].cell))
    instances = [SimpleNamespace(cell=s.cell, structure=s) for s in structures.values()]
    m = SimpleNamespace(layers=layers, instances=instances, structure_limb=[0, 0, 0, 0, 0, 1, 2])
    drawn = cover_skin.drawn_parts(SimpleNamespace(number={sid: k for k, sid in enumerate(ids)}), m)
    clear = detail.spec()["clear"]
    given = {part: sorted(distance * 1000 for _, _, distance in found) for part, found in drawn.items()}
    # the muscles of the eye and the ear are left out, and the eyes, which shape the skin themselves
    assert given["head"] == pytest.approx(sorted([clear["head"]["tarsal_plates"], clear["head"]["rest"]]))
    assert given["hand"] + given["foot"] == pytest.approx([clear["hand"]["rest"], clear["foot"]["rest"]])


@built
def test_the_finer_skin_begins_where_the_file_says():
    cuts, meshes, own = detail.cuts(), lattice.load_meshes(), detail.spec()["cuts"]
    y = {sid: np.concatenate([V[:, 1] for _, V, _ in meshes[sid]]) for sid in ("mandible", "hand_bones", "tibia")}
    ends = {"head": y["mandible"].min(), "hand": y["hand_bones"].max(), "foot": y["tibia"].min()}
    for part, (height, above, centre) in cuts.items():
        assert height == pytest.approx(ends[part] + (-1 if above else 1) * own[part] / 1000), part
        assert abs(centre[1] - height) < 0.01 and above == (part == "head"), part
    assert -0.32 < cuts["hand"][2][0] < -0.2 < cuts["foot"][2][0] < -0.05  # the right limbs


@needs_source
@pytest.mark.parametrize("bones", ["hand_bones", "foot_bones"])
def test_the_phalanges_of_a_digit_run_on_from_each_other(bones):
    digits = detail._digits(bones)
    assert len(digits) == 14
    for d in "12345":
        chain = [digits[k + d][:2] for k in ("PP", "MP", "DP") if k + d in digits]
        for (base, tip), (following, end) in zip(chain, chain[1:]):
            assert np.linalg.norm(following - tip) < 0.006, d  # a joint lies between
            one, other = tip - base, end - following
            turn = np.degrees(np.arccos(one @ other / np.linalg.norm(one) / np.linalg.norm(other)))
            assert turn < 40, (d, turn)


# ------------------------------------------------------------------------------- the marks


def _marked(P):
    """{mark: which points it holds}."""
    given = detail.marks(P)
    assert tuple(given) == MARKS
    return {name: inside > 0 for name, inside in given.items()}


@built
@needs_source
@with_blender
def test_pupil_iris_and_the_white_lie_within_each_other_and_the_lids():
    r = np.array([0, 1.5, 2.5, 5.5, 6.5, 9]) / 1000
    for side in (-1, 1):
        on = _marked(_over_eye(side * r))
        assert on["pupil_front"].tolist() == [True, True] + [False] * 4
        assert on["iris_front"].tolist() == [True] * 4 + [False] * 2 and on["eye_front"].all()
        assert not (on["lips"] | on["eyebrows"] | on["nails"]).any()
    upper, lower = (np.interp(0, *line.T) for line in lids.margins())
    for up, seen in ((upper - 0.0002, True), (upper + 0.0002, False), (lower + 0.0002, True), (lower - 0.0002, False)):
        assert _marked(_over_eye(0, up=up))["eye_front"][0] == seen
    assert not _marked(lids.back(np.array([[0.0, 0.0, -0.18]])))["eye_front"].any()  # the back of the head


@built
@needs_source
@with_blender
def test_lips_and_brows_are_marked_where_the_source_has_them():
    skin = bp3d.load(*lattice.SKIN)[0]
    skin = skin[skin[:, 0] < 0]
    for name, element, lo, hi in (("lips", detail.LIPS, (-30, 1440, 160), (0, 1472, 200)),
                                  ("eyebrows", detail.BROWS, (-60, 1530, 140), (-5, 1555, 195))):  # fmt: skip
        V = bp3d.load(*element)[0]
        on = _marked(V[V[:, 0] < 0])
        assert on[name].all() and not any(on[other].any() for other in MARKS if other != name)
        there = skin[_marked(skin)[name]] * 1000
        assert len(there) > 20 and (there > lo).all() and (there < hi).all()  # and nowhere else on the body


@built
@needs_source
@with_blender
def test_ten_nails_of_the_sizes_given_lie_on_the_backs_of_the_digits():
    own = detail.spec()["nails"]
    skin = bp3d.load(*lattice.SKIN)[0]
    P = skin[skin[:, 0] < 0]
    P = P[_marked(P)["nails"]]
    sizes = [size[:2] for part in ("hand", "foot") for size in own[part].values()]
    held = np.zeros(len(P), bool)
    for (middle, (across, back, along), wide, tall), size in zip(detail._nails(), sizes, strict=True):
        assert np.allclose(np.array([wide, tall]) * 2000, size)
        q = P - middle
        on = (np.abs(q @ across) <= wide) & (np.abs(q @ along) <= tall) & (np.linalg.norm(q, axis=1) < 0.02)
        assert on.sum() >= 4 and (q[on] @ back > 0).all()
        assert not (held & on).any()
        held |= on
    assert held.all()


@built
@needs_source
@with_blender
def test_there_is_no_fat_under_eyes_lips_nose_ears_and_nails():
    middle = {part: detail._nails()[k][0] + 0.005 * detail._nails()[k][1][1] for part, k in (("thumb", 0), ("toe", 5))}
    ear, lips = (bp3d.load(*element)[0] for element in (detail.ear.SKIN, detail.LIPS))
    none = np.array([*_over_eye([0.0, 0.009]), *_over_eye([0.004], off=0.0025, up=0.006), ear[ear[:, 0] < 0][0],
                     lips[lips[:, 0] < 0][0], *middle.values()])  # fmt: skip
    assert detail.bare(none).all()
    some = np.array([(-30, 1585, 160), (-60, 1470, 140), (-20, 1425, 180), (-100, 1200, 120), (-260, 760, 150),
                     (-80, -80, 60)]) / 1000  # fmt: skip
    assert not detail.bare(some).any() and not detail.bare(some, cover_fat.BARE_ROUND).any()


@built
@needs_source
@with_blender
def test_the_balls_of_the_file_say_where_the_nose_has_no_fat():
    own, round_ = detail.spec()["head"], 0.012
    for balls, more in (("bare", round_), ("still", 0.0)):
        for *at, r in own[balls]:
            ways = np.array([(0, 0.3, 1), (-0.5, 0.6, 0.6)])
            ways /= np.linalg.norm(ways, axis=1, keepdims=True)
            on = lambda off: (np.array(at) + ways * (r + off)) / 1000  # noqa: B023, E731
            assert detail.bare(on(-0.2)).all() == (balls == "bare")
            assert detail.bare(on(1000 * more - 0.2), round_).all()
            if balls == "still":  # it only keeps the skin from rising
                assert not detail.bare(on(-r)).any()


# ------------------------------------------------------------------------------- on the skin as it is built


@functools.cache
def _skin(body):
    """The built skin: (vertices, faces, structure of each face)."""
    path = build_of(body) / "cover.pkl"
    if not path.exists():
        pytest.skip(f"build the {body} cover first")
    layer = pickle.loads(path.read_bytes()).layers["skin"]
    name = {s.cell: s.id for s in catalog.load() if s.layer == "skin"}
    F = layer.F.astype(np.int64)
    return layer.V.astype(np.float64), F, np.array([name[cell] for cell in layer.cell[F[:, 0]].tolist()])


def _pieces(body, name):
    """[(middle, area)] of the connected pieces of a part of the built skin."""
    V, F, part = _skin(body)
    F = F[part == name]
    key = np.unique(np.round(V, 6), axis=0, return_inverse=True)[1].ravel()  # along a border points are double
    label = meshops.components(key[F], len(V))
    area, middle = meshops.face_areas(V, F), V[F].mean(axis=1)
    return [(np.average(middle[label == k], axis=0, weights=area[label == k]), area[label == k].sum() * 1e6)
            for k in np.unique(label)]  # fmt: skip


@pytest.mark.parametrize("body", BODIES)
def test_the_built_skin_has_two_eyes_two_brows_and_twenty_nails(body):
    _skin(body)  # skipped where it is not built
    meshes = lattice.load_meshes(build_of(body))
    eye = meshes["eyeball"][0][1]
    axis = (eye.min(axis=0) + eye.max(axis=0))[:2] / 2
    for name, lo, hi in (("pupil_front", 8, 16), ("iris_front", 70, 145), ("eyebrows", 120, 700)):
        pieces = _pieces(body, name)  # mm2
        assert len(pieces) == 2 and all(lo < area < hi for _, area in pieces), (name, pieces)
        for middle, _ in pieces:
            beside, above = (np.abs(middle[0]) + axis[0], middle[1] - axis[1])
            assert (0.012 < above < 0.035) if name == "eyebrows" else np.hypot(beside, above) < 0.002, name
    teeth = np.concatenate([V for sid in ("upper_teeth", "lower_teeth") for _, V, _ in meshes[sid]])
    for middle, _ in _pieces(body, "lips"):
        assert abs(middle[0]) < 0.03 and teeth[:, 1].min() - 0.01 < middle[1] < teeth[:, 1].max() + 0.01
    nails = [middle * [np.sign(-middle[0]), 1, 1] for middle, _ in _pieces(body, "nails")]
    bones = {(sid, key): V for sid in ("hand_bones", "foot_bones") for key, V, _ in meshes[sid]}
    under = [min(bones, key=lambda b: np.linalg.norm(bones[b] - middle, axis=1).min()) for middle in nails]  # noqa: B023
    assert sorted(under) == sorted(2 * [(sid, f"DP{d}") for sid in ("hand_bones", "foot_bones") for d in "12345"])


@pytest.mark.parametrize("body", BODIES)
def test_the_lids_of_the_finished_skin_stand_where_they_were_made(body):
    V, F, part = _skin(body)
    size = np.ptp(lattice.load_meshes(build_of(body))["eyeball"][0][1], axis=0)[:2] / (eyes.spec()["width"] / 1000)
    points = {name: V[np.unique(F[part == name])] for name in ("eye_front", "iris_front", "pupil_front")}
    points = {name: P[P[:, 0] < 0] for name, P in points.items()}
    axis = (points["pupil_front"].min(axis=0) + points["pupil_front"].max(axis=0)) / 2
    iris = (points["iris_front"] - axis)[:, 1] / size[1]
    assert iris.max() == pytest.approx(0.0042, abs=0.0003)  # the upper lid covers more of the iris than the lower
    assert -iris.min() == pytest.approx(0.0059, abs=0.0003)
    white, own = np.ptp(points["eye_front"][:, 0]) / size[0], lids.spec()  # from the outer corner to the caruncle
    assert white == pytest.approx(own["outer"][0] - own["inner"][0] - own["caruncle"], abs=0.0016)


def _solid(lo, hi, h=0.0005):
    """(grid, which of its voxels the built skin of the source's body encloses)."""
    V, F, _ = _skin("male")
    grid = voxel.Grid.around(np.array(lo) / 1000, np.array(hi) / 1000, h, pad=0)
    return grid, voxel.voxelize(V, F, grid)


def test_nostrils_and_ears_are_open():
    for name in ("nostril", "meatus"):
        own = detail.spec()["head"][name]
        at, along = np.array(own["at"]), np.array(own["along"], float) / np.linalg.norm(own["along"])
        grid, solid = _solid(at - 14, at + 14)
        lies = lambda p: solid[tuple(np.round(grid.index(p / 1000)).astype(int))]  # noqa: B023, E731
        assert not lies(at), name
        inward = along if name == "meatus" else -along
        assert lies(at + inward * (own["radii"][2] + 3)), name  # it ends in the head


@needs_source
def test_five_toes_stand_apart_in_front_of_their_webs():
    grid, solid = _solid((-180, -85, 160), (-85, -40, 250))
    x, digits = solids.coords(grid), detail._toes()
    away = np.stack([np.sqrt(sum((x[a] - digits["PP" + d][1][a]) ** 2 for a in range(3))) for d in "12345"])
    ahead = np.stack([np.broadcast_to(a, grid.shape) for a in detail.before_webs(x, digits)])
    ahead = np.take_along_axis(ahead, away.argmin(axis=0)[None], axis=0)[0]
    label, _ = ndimage.label(solid & (ahead > 0.006))
    sizes = np.sort(np.bincount(label.ravel())[1:])[::-1] * grid.h**3 * 1e6
    assert (sizes > 0.5).sum() == 5, sizes  # cm3


def test_the_navel_is_an_even_hollow_that_runs_out_and_lies_in_front_alone():
    own = detail.spec()["navel"]
    x, y = np.meshgrid(np.linspace(-0.03, 0.03, 61), np.linspace(-0.03, 0.03, 61), indexing="ij")
    V = np.stack([x, y + own["at"][1] / 1000, np.full(x.shape, 0.2)], axis=-1).reshape(-1, 3)
    ahead, off = np.tile([0.0, 0.0, 1.0], (len(V), 1)), np.hypot(x, y).ravel() * 1000
    into, near = detail.navel(V, ahead)
    assert into.max() * 1000 == pytest.approx(own["deep"]) and off[into.argmax()] < 0.1
    assert (into[off > own["wide"]] == 0).all() and (np.diff(into[np.argsort(off)]) < 1e-9).all()
    assert near[off < own["wide"]].all() and not near.all()
    assert not detail.navel(V, -ahead)[0].any()
