import numpy as np
import pytest
from skimage import measure

from pipeline import evened, holes, lattice, meshops, native, voxel
from pipeline.lattice import SURFACE_OFFSET, H
from pipeline.paths import BODIES, build_of

SHAPE = (64, 56, 28)
GRID = voxel.Grid((0, 0, 0), SHAPE, H)
X, Y, Z = np.indices(SHAPE)
PLATE = (X > 5) & (X < 58) & (Y > 5) & (Y < 50) & (np.abs(Z - 13) <= 1)
ROUND = np.hypot(X - 30, Y - 28)
WITHOUT_GAPS = """latissimus_dorsi trapezius_lower trapezius_middle trapezius_upper pectoralis_major_sternocostal
    pectoralis_major_abdominal pectoralis_major_clavicular external_oblique internal_oblique transversus_abdominis
    rectus_abdominis infraspinatus rhomboids gluteus_maximus adductor_magnus psoas_major splenius
    semispinalis_capitis""".split()


def _field(solid, smooth=0.8):
    return voxel.sdf(solid, H, smooth)


def _mesh(field):
    return voxel.mesh(field, GRID, level=SURFACE_OFFSET)


def _holes(field):
    V, F = _mesh(field)
    assert meshops.edge_stats(F) == (0, 0)
    return holes.through(V, F)


def _of_cells(solid):
    solid = np.pad(solid, 1)
    parts, hollows = voxel.labelled(solid)[1], measure.label(~solid, connectivity=3).max() - 1
    return parts, parts + hollows - measure.euler_number(solid, connectivity=1)


def _twisted():
    turn = (X - 32) / 64 * np.pi
    along = (Y - 28) * np.cos(turn) + (Z - 13.5) * np.sin(turn)
    through = (Z - 13.5) * np.cos(turn) - (Y - 28) * np.sin(turn)
    return (X > 4) & (X < 60) & (np.abs(along) < 11) & (np.abs(through) < 1.3)


def _blobs(seed, least=0.03):
    return voxel.smoothed(np.random.default_rng(seed).normal(size=SHAPE), 1.5) > least


def test_holes_are_counted_in_every_piece():
    ring = PLATE & (ROUND > 6)
    both = ring & (np.abs(X - 46) > 1) & ~((np.abs(X - 52) < 2) & (np.abs(Y - 28) < 3))
    assert [_holes(_field(solid)) for solid in (PLATE, ring, both)] == [0, 1, 2]


@pytest.mark.parametrize("solid", [_blobs(0), np.random.default_rng(0).random(SHAPE) < 0.5], ids=["blobs", "noise"])
def test_the_number_of_euler_is_that_of_the_cells(solid):
    expected = measure.euler_number(solid, connectivity=1)
    assert native.compiled("holes", "euler")(solid, SHAPE) == expected != 0


@pytest.mark.parametrize("hole", [ROUND < 3, (np.abs(X - 30) < 2) & (np.abs(Y - 28) < 15)], ids=["round", "slit"])
def test_a_narrow_hole_is_closed_by_a_skin_in_its_middle_and_nothing_else_changes(hole):
    solid = PLATE & ~hole
    shut = holes.closed(solid, 8)
    assert _of_cells(solid) == (1, 1) and _of_cells(shut) == (1, 0)
    assert (shut >= solid).all() and not (shut & ~solid & ~hole).any()
    assert np.isin(np.unique(Z[shut & ~solid]), (12, 13, 14)).all()


@pytest.mark.parametrize("gap", [ROUND < 6, (np.abs(X - 30) < 2) & (Y > 15), np.abs(X - 30) < 2],
                         ids=["wide", "open to one side", "between two parts"])  # fmt: skip
def test_a_gap_that_is_wide_or_open_stays(gap):
    solid = PLATE & ~gap
    assert np.array_equal(holes.closed(solid, 8), solid)


@pytest.mark.parametrize("seed", range(3))
def test_a_hollow_that_the_outside_does_not_reach_is_filled(seed):
    solid = np.pad(_blobs(seed, least=-0.08), 1)
    full, empty = solid.copy(), measure.label(~solid, connectivity=3)
    native.compiled("holes", "filled")(full, full.shape)
    assert np.array_equal(full, empty != empty[0, 0, 0]) and (full & ~solid).sum() > 100


def test_parts_that_meet_on_the_diagonal_alone_are_joined_and_a_crumb_is_not():
    corner = PLATE & ((X < 30) & (Y < 28) | (X >= 30) & (Y >= 28))
    crumb = (X == 58) & (Y == 50) & (Z == 13)
    whole = holes.joined(corner | crumb)
    assert [_of_cells(solid)[0] for solid in (corner | crumb, whole)] == [3, 2]
    assert 0 < (whole & ~corner & ~crumb).sum() < 30 and (whole >= corner).all()
    apart = PLATE & (np.abs(X - 30) > 1)
    assert np.array_equal(holes.joined(apart), apart)


@pytest.mark.parametrize("solid, many", [(_blobs(0), False), (np.random.default_rng(0).random(SHAPE) < 0.2, True)])
def test_all_cells_where_two_parts_touch_on_the_diagonal_are_found_in_order(solid, many, monkeypatch):
    monkeypatch.setattr(holes, "PART", 5)
    labels, parts = voxel.labelled(solid)
    size = np.bincount(labels.ravel())
    held, expected = np.where(size < holes.PART, 0, np.arange(parts + 1))[np.pad(labels, 1)], []
    for way in np.array(holes.DIAGONALS) - 1:
        there = np.roll(held, tuple(-way), axis=(0, 1, 2))
        at = np.argwhere((held > 0) & (there > 0) & (held != there)) - 1
        expected.append(np.stack([at, at + way], axis=1))
    found = holes._touching(labels, parts)
    assert np.array_equal(found, np.concatenate(expected)) and (len(found) > 1024) == many and len(found)


def test_a_torn_strand_is_sewn_and_folds_close_together_stay_apart():
    rim = (np.abs(ROUND - 18) < 3) & (np.abs(Z - 13) <= 1)
    torn = rim & ~((np.abs(X - 30) < 1) & (Y > 28))
    sewn = holes.sewn(torn, 2)
    assert _of_cells(torn) == (1, 0) and _of_cells(sewn) == (1, 1)
    assert (sewn >= torn).all() and (np.abs(X - 30)[sewn & ~torn] < 4).all()
    folded = PLATE & ~((np.abs(X - 30) < 1) & (Y > 44))
    assert np.array_equal(holes.sewn(folded, 2), folded)


def test_a_dent_that_smoothing_wears_through_is_closed_again():
    field = _field(PLATE & ~((ROUND < 5) & (Z != 13)), smooth=1.2)
    assert _holes(field) == 1
    mended = holes.mended(field, SURFACE_OFFSET, H, 0.010)
    assert _holes(mended) == 0 and np.array_equal(mended[ROUND > 15], field[ROUND > 15])


def test_places_far_apart_are_mended_as_if_all_were_one(monkeypatch):
    dents = (np.hypot(X - 14, Y - 14) < 5) | (np.hypot(X - 49, Y - 41) < 5)
    field, groups, found = _field(PLATE & ~(dents & (Z != 13)), smooth=1.2), holes._groups, []
    monkeypatch.setattr(holes, "_groups", lambda *given: found.append(groups(*given)) or found[-1])
    mended = holes.mended(field, SURFACE_OFFSET, H, 0.010)
    monkeypatch.setattr(holes, "_groups", lambda at, _: [at])
    assert np.array_equal(holes.mended(field, SURFACE_OFFSET, H, 0.010), mended)
    assert len(found[-1]) == 2 and _holes(field) == 2 and _holes(mended) == 0


@pytest.mark.parametrize("seed", range(3))
def test_cells_change_only_where_no_hole_opens_no_part_breaks_off_and_no_two_join(seed):
    solid, wanted = _blobs(seed), _blobs(seed + 10)
    turn = np.random.default_rng(seed).random(SHAPE)
    before = _of_cells(solid)
    more = holes.towards(solid, solid | wanted, turn)
    less = holes.towards(solid, solid & wanted, turn)
    assert before[1] > 50 and (more != solid).sum() > 500 and (less != solid).sum() > 500
    assert _of_cells(more)[0] == before[0] and _of_cells(more)[1] <= before[1]
    assert _of_cells(less)[0] <= before[0] and _of_cells(less)[1] == before[1]


@pytest.mark.parametrize("seed", range(3))
def test_a_surface_has_the_holes_of_its_cells_once_none_meet_on_the_diagonal_alone(seed):
    solid = _blobs(seed)
    clear = holes.cleared(solid, np.ones(SHAPE))
    before, after = _of_cells(solid), _of_cells(clear)
    assert after[0] == before[0] and after[1] <= before[1] and (clear != solid).mean() < 0.02
    inner = np.pad(clear[1:-1, 1:-1, 1:-1], 1)
    clear = holes.cleared(inner, np.ones(SHAPE))
    assert _holes(np.where(clear, -H, H).astype(np.float32)) == _of_cells(clear)[1]


@pytest.mark.parametrize("solid", [PLATE & ~((ROUND < 7) & (Z != 13)), _twisted()], ids=["dent", "twisted strap"])
def test_evening_and_the_ripple_never_open_a_hole(solid):
    field = _field(solid)
    even = evened.along_rims(field, GRID, SURFACE_OFFSET, *_mesh(field))
    rough = evened.rippled(even, GRID, SURFACE_OFFSET)
    assert (even != field).any() and np.abs(rough - even).max() == pytest.approx(evened.RIPPLE, rel=0.05)
    before = _holes(holes.mended(field, SURFACE_OFFSET, H, 0))
    assert _holes(even) <= before and _holes(rough) == _holes(even)


@pytest.mark.parametrize("body", BODIES)
def test_broad_muscles_have_no_holes(body):
    if not (build_of(body) / "meshes.npz").exists():
        pytest.skip("run `uv run python -m pipeline all`, plain and with --body female, first")
    meshes = lattice.load_meshes(build_of(body))
    found = {sid: holes.through(V, F) for sid in WITHOUT_GAPS for _, V, F in meshes[sid]}
    assert found == dict.fromkeys(WITHOUT_GAPS, 0)
