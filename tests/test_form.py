"""Her outline (pipeline/form.py)."""

import pickle

import numpy as np
import pytest

from pipeline import form, meshops
from pipeline.paths import BODIES, build_of

from .shapes import box, needs_cover, with_blender

pytestmark = needs_cover

HERS = BODIES[1]
made = pytest.mark.skipif(
    not all((build_of(body) / "cover.pkl").exists() for body in BODIES), reason="build the covers of both bodies first"
)


def test_a_section_is_measured_as_a_tape_does():
    V, F = box((-0.2, 0, -0.1), (0.2, 1, 0.1))
    (points,) = form._loops(V, F, 0.5)
    assert form._size(points) == pytest.approx((0.4, 0.2, 1.2))
    notched = np.array([[0, 0], [1, 0], [1, 1], [0.5, 0.2], [0, 1]], float)
    assert form._size(notched)[2] == pytest.approx(4)  # over the notch, not into it


def test_a_move_runs_smoothly_between_its_levels_and_out_beyond_them(monkeypatch):
    monkeypatch.setattr(form, "spec", lambda body=None: {"still": {"body": [0.1, 0.9], "arm": [0.1, 0.9]}})
    height = np.linspace(0, 1, 201)
    V = np.column_stack([np.full(201, -0.1), height, np.zeros(201)])
    ways = {"side": (-1.0, 0.0, 0.0), "front": (0.0, 0.0, 1.0), "back": (0.0, 0.0, -1.0)}
    levels = [("trunk", share, None, 0.5) for share in (0.4, 0.5, 0.6)]
    even = np.array([[0.01, 0.0, 0.0], [0.02, 0.0, 0.0], [0.01, 0.0, 0.0]])  # out at the sides alone
    for way, normal in ways.items():
        out = form._between(V, np.tile(normal, (201, 1)), levels, even, np.zeros(201, bool))
        if way != "side":
            assert np.abs(out).max() == 0
            continue
        assert out[100] == pytest.approx(0.02, abs=0.0015) and np.abs(out[[0, 10, 190, 200]]).max() < 1e-4
        assert np.abs(np.diff(out, 2)).max() < 2e-4  # without a corner at a level


def _skin(body):
    skin = pickle.loads((build_of(body) / "cover.pkl").read_bytes()).layers["skin"]
    return skin.V.astype(np.float64), skin.F.astype(np.int64)


@made
def test_her_girths_have_the_ratios_of_women_s_to_men_s(monkeypatch):
    monkeypatch.setattr(form, "_his_skin", lambda: _skin(BODIES[0]))
    V, F = _skin(HERS)
    # the armpit's fold, opened and evened out after this, takes 4.1 mm more off the girth of her arm below it than off
    # his: 0.7 mm of its radius
    for limb, off in (("trunk", 0.007), ("leg", 0.004), ("arm", 0.005)):
        for _, share, asked, _ in form._asked(limb, np.array(form.spec(HERS)[limb])):
            if limb == "trunk" and share > 0.655:
                continue  # the breasts come on top
            breadth, depth, girth = form._size(form._section(V, F, share, limb))
            got = (breadth, depth) if limb == "trunk" else (girth, girth)
            assert np.allclose(got, asked, atol=off), (limb, round(share, 3), np.subtract(got, asked) * 1000)


@with_blender
def test_no_ridge_runs_round_her_hips_and_no_corner_round_her_waist():
    """The profile of her back, from the side and from behind, bends nowhere as an edge does."""
    if not (build_of(HERS) / "cover.pkl").exists():
        pytest.skip("build the female cover first")
    V, F = _skin(HERS)
    tree, low, tall = meshops.triangle_tree(V, F), V[:, 1].min(), np.ptp(V[:, 1])
    heights = low + tall * np.arange(0.50, 0.68, 0.008)
    lines = [[tree.ray_cast((-x, y, -0.5), (0, 0, 1))[0][2] for y in heights] for x in (0.05, 0.07, 0.09, 0.105, 0.11)]
    lines.append([form._section(V, F, (y - low) / tall, "trunk")[:, 0].min() for y in heights])
    for line, most in zip(lines, [22] * 5 + [12]):  # degrees; 38 at the ridge there was, 28 and 20 at the waist
        slope = np.degrees(np.arctan2(np.diff(line), np.diff(heights)))
        assert np.abs(np.diff(slope)).max() < most, np.round(slope)
