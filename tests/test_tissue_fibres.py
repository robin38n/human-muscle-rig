"""The harmonic field against its solution in a straight block, and fibres that get where they lead."""

import numpy as np
import pytest

from pipeline.tissue import cage, fibres, region

from .test_tissue_equilibrium import box


def _bar():
    """A bar of 80 mm whose ends lie on planes of the lattice."""
    V, F = box([0.0, 0.0011, 0.0013], [0.08 - 1e-9, 0.0289, 0.0287], (10, 4, 4))
    own = cage.around(V, F, 0.01)
    return own, np.flatnonzero(own.X[:, 0] < 1e-6), np.flatnonzero(own.X[:, 0] > 0.08 - 1e-6)


def test_the_field_of_a_straight_block_rises_evenly_along_it():
    """phi = x / L: at most 1e-5 off, directions within 0.1 degrees at the 95th percentile (specification 4.2)."""
    own, start, stop = _bar()
    found = fibres.of(own, start, stop)
    assert np.abs(found.potential - own.X[:, 0] / 0.08).max() <= 1e-5
    angle = np.degrees(np.arccos(np.clip(np.abs(found.direction[found.clear][:, 0]), 0, 1)))
    assert found.clear.sum() == own.kept.sum() and np.percentile(angle, 95) <= 0.1
    assert (found.direction[found.clear][:, 0] > 0).all()  # from the origin to the insertion
    assert np.allclose(found.section, own.described()["volume"] / 0.08, rtol=1e-6) and not found.tendon.any()


def test_every_line_from_inside_the_block_reaches_its_far_end():
    own, start, stop = _bar()
    found = fibres.of(own, start, stop)
    g = np.linspace(0.004, 0.026, 6)
    points = np.array([[0.001, y, z] for y in g for z in g])
    ways = fibres.lines(own, found, points)
    assert all(end for _, end, _ in ways) and max(off for *_, off in ways) == 0
    assert max(np.ptp(way[:, 1:], axis=0).max() for way, *_ in ways) < 1e-6


def test_a_part_that_no_end_holds_has_no_direction():
    one, other = (
        box([0.001, 0.001, 0.001], [0.079, 0.019, 0.019], (8, 2, 2)),
        box([0.001, 0.001, 0.041], [0.079, 0.019, 0.059], (8, 2, 2)),
    )
    V, F = np.concatenate([one[0], other[0]]), np.concatenate([one[1], other[1] + len(one[0])])
    own = cage.around(V, F, 0.01)
    low = own.X[:, 2] < 0.03
    found = fibres.of(own, np.flatnonzero(low & (own.X[:, 0] < 0.005)), np.flatnonzero(low & (own.X[:, 0] > 0.075)))
    above = own.X[np.maximum(own.corners, 0)][:, :, 2].max(1) > 0.03
    assert found.clear[~above].any() and not found.clear[above].any()
    assert np.isnan(found.potential[~low]).all()


def test_a_tendon_thinner_than_what_tells_the_filling_still_joins_the_two_ends():
    """A strand of 0.6 mm between two blocks, where a cube of 10 mm asks at 1.7 mm steps what it holds."""
    ends_ = (
        box([0.001, 0.001, 0.001], [0.025, 0.029, 0.029], (3, 3, 3)),
        box([0.115, 0.001, 0.001], [0.139, 0.029, 0.029], (3, 3, 3)),
    )
    strand = box([0.024, 0.0141, 0.0141], [0.116, 0.0147, 0.0147], (6, 1, 1))
    parts = [ends_[0], strand, ends_[1]]
    V = np.concatenate([p[0] for p in parts])
    F = np.concatenate([p[1] + s for p, s in zip(parts, np.cumsum([0, *(len(p[0]) for p in parts)]))])
    own = cage.around(V, F, 0.01)
    assert own.kept.any(1).all()
    found = fibres.of(own, np.flatnonzero(own.X[:, 0] < 0.005), np.flatnonzero(own.X[:, 0] > 0.135))
    assert not np.isnan(found.potential).any()
    thin = own.kept & (np.abs(own.middle[..., 0] - 0.07) < 0.02)
    assert (found.tendon[thin] > 0.9).all()
    thick = own.kept & (own.middle[..., 0] < 0.02)
    assert (found.tendon[thick & (own.fill > 0.9)] < 0.5).any()


def test_a_tendon_that_was_lost_is_bridged_and_one_too_far_is_not_guessed():
    one, other = (
        box([0.001, 0.001, 0.001], [0.03, 0.02, 0.02], (3, 2, 2)),
        box([0.042, 0.001, 0.001], [0.07, 0.02, 0.02], (3, 2, 2)),
    )
    V, F = np.concatenate([one[0], other[0]]), np.concatenate([one[1], other[1] + len(one[0])])
    ends = {"from": {"a": np.flatnonzero(V[:, 0] < 0.002)}, "to": {"b": np.flatnonzero(V[:, 0] > 0.069)}}
    also, gaps = region._bridged(V, F, ends, 0.0007)
    assert np.allclose(gaps, [0.012]) and also[:, 0].min() >= 0.03 - 1e-9 and also[:, 0].max() <= 0.042 + 1e-9
    for places, joined in ((also, True), ((), False)):
        own = cage.around(V, F, 0.008, also=places)
        phi = fibres.of(own, np.flatnonzero(own.X[:, 0] < 0.004), np.flatnonzero(own.X[:, 0] > 0.066)).potential
        assert joined == (not np.isnan(phi).any())
    far = V + np.where(V[:, :1] > 0.035, [0.05, 0, 0], 0)
    with pytest.raises(ValueError, match="62 mm from the rest"):
        region._bridged(far, F, ends, 0.0007)
    whole = {"from": {"a": np.arange(len(V))}, "to": {"b": np.arange(len(V))}}
    assert not region._bridged(V, F, whole, 0.0007)[1]  # each part has both ends, as those between the ribs
