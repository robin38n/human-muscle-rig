import pickle

import numpy as np
import pytest

from pipeline import meshops
from pipeline.checks import edges
from pipeline.checks.places import limit_of
from pipeline.paths import BODIES, build_of

CORNER, ROOT = np.array([-0.10, 0.19, 0.0]), np.array([-0.12, 0.25, 0.0])
ALONG = 121


def patch(at, n=ALONG):
    s, t = (k.ravel() for k in np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij"))
    V = np.stack(np.broadcast_arrays(*at(s, t)), axis=1)
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    return V, np.concatenate([np.stack([a, a + 1, a + n], 1), np.stack([a + n, a + 1, a + n + 1], 1)])


def straight(y):
    return 0.5 * y


def rising(out):
    return 0.15 + 0.2 * (out - 0.08)


def flat(out, y):
    return 0.0


def back(outer=straight, upper=rising, relief=flat, over=flat, more=()):
    def trapezius(s, t):
        y = 0.27 * t
        return -outer(y) * s, y, -0.012 - over(outer(y) * s, y)

    def latissimus(s, t):
        out = 0.02 + 0.15 * s
        return -out, upper(out) * t, -relief(out, upper(out) * t)

    parts = [
        (edges.TRAPEZIUS, patch(trapezius)),
        (edges.LATISSIMUS, patch(latissimus)),
        (edges.OTHER, patch(lambda s, t: (0.02 - 0.22 * s, 0.35 * t - 0.05, 0.03), 9)),
        (edges.ARM, patch(lambda s, t: (-0.16 - 0.05 * s, 0.40 * t - 0.05, -0.03), 9)),
        *more,
    ]
    P, F = meshops.merge([mesh for _, mesh in parts])
    kind = np.repeat([of for of, _ in parts], [len(faces) for _, (_, faces) in parts])
    return [edges.look(P, F, kind, kind, CORNER, ROOT, view) for view in edges.VIEWS]


def beyond_limits(of_bodies=all, **shape):
    found = edges.beyond(back(**shape), back())
    return {
        key for key, value in found.items() if of_bodies(value > limit_of(edges.LIMITS[key], body) for body in BODIES)
    }


def spot(out, y, size):
    return lambda o, h: np.exp(-((o - out) ** 2 + (h - y) ** 2) / size**2)


def plate(of, out, y, size, depth):
    return of, patch(lambda s, t: (-out - size * (s - 0.5), y + size * (t - 0.5), -depth), 9)


def test_straight_and_gently_curved_edges_over_a_broad_swelling_pass():
    assert not beyond_limits(any)
    swelling = spot(0.11, 0.10, 0.035)
    assert not beyond_limits(
        any,
        outer=lambda y: straight(y) + 0.008 * np.sin(np.pi * np.clip(y / 0.27, 0, 1)),
        upper=lambda out: rising(out) - 0.006 * np.sin(np.pi * np.clip((out - 0.07) / 0.1, 0, 1)),
        relief=lambda out, y: 0.008 * swelling(out, y),
    )


@pytest.mark.parametrize("way", (-1, 1))
def test_a_notch_or_a_tooth_in_either_edge_is_found(way):
    def bump(at, middle, deep=0.012):
        return way * deep * np.exp(-(((at - middle) / 0.008) ** 2))

    of_trapezius = beyond_limits(outer=lambda y: straight(y) + bump(y, 0.11))
    assert {("bent", "trapezius"), ("rough", "trapezius")} <= of_trapezius
    assert ("rough", "latissimus") in beyond_limits(upper=lambda out: rising(out) + bump(out, 0.12))
    assert ("bent", "latissimus") in beyond_limits(upper=lambda out: rising(out) + bump(out, 0.12, 0.018))


def test_an_edge_of_trapezius_that_goes_in_and_out_again_is_hollow():
    assert ("hollow", "trapezius") in beyond_limits(outer=lambda y: straight(y) - 0.02 * np.sin(2 * np.pi * y / 0.27))


def test_latissimus_over_its_cover_is_found_as_a_tongue_and_as_an_island():
    tongue, island = plate(edges.LATISSIMUS, 0.05, 0.12, 0.03, 0.016), plate(edges.LATISSIMUS, 0.03, 0.15, 0.015, 0.016)
    assert ("over", "") in beyond_limits(more=[tongue])
    assert ("over", "") in beyond_limits(more=[island])


@pytest.mark.parametrize("way", (-1, 1))
def test_a_pit_and_a_lump_make_folds(way):
    near = spot(0.11, 0.08, 0.008)
    assert ("dark", "latissimus") in beyond_limits(relief=lambda out, y: way * 0.007 * near(out, y))
    near = spot(0.05, 0.18, 0.008)
    assert ("dark", "trapezius") in beyond_limits(over=lambda out, y: way * 0.007 * near(out, y))


def test_a_flap_is_uneven():
    assert ("uneven", "latissimus") in beyond_limits(more=[plate(edges.LATISSIMUS, 0.11, 0.08, 0.03, 0.005)])


def test_bone_beside_the_corner_is_bare_and_farther_away_is_not():
    assert ("bare", "") in beyond_limits(more=[plate(edges.BONE, 0.12, 0.20, 0.02, 0.0)])
    assert not beyond_limits(any, more=[plate(edges.BONE, 0.12, 0.28, 0.02, 0.0)])


@pytest.fixture(scope="module", params=BODIES)
def built(request):
    stored = build_of(request.param) / "model.pkl"
    if not stored.exists():
        pytest.skip("build the model first")
    return pickle.loads(stored.read_bytes())


def test_both_edges_are_seen_in_every_pose(built):
    seen = edges.Back(built)
    for name, spec in {"at rest": {}, **edges.POSES}.items():
        for view in seen.seen(spec):
            assert view["rough", "trapezius"] > 0 and view["rough", "latissimus"] > 0, name


def test_the_edges_of_the_back_stay_smooth(built):
    ok, detail = edges.check_edges(built)
    assert ok, detail
