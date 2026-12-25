"""The skin as an elastic sheet (pipeline/elastic.py)."""

import numpy as np
from scipy.sparse.linalg import spsolve

from pipeline import elastic


def _flat(count=9, step=0.01):
    """A square of faces in the plane, and its points' places."""
    x, y = np.meshgrid(np.arange(count) * step, np.arange(count) * step, indexing="ij")
    at = np.arange(count**2).reshape(count, count)
    a, b, c, d = (q.ravel() for q in (at[:-1, :-1], at[1:, :-1], at[1:, 1:], at[:-1, 1:]))
    return np.stack([x.ravel(), y.ravel(), 0 * x.ravel()], axis=1), np.r_[np.c_[a, b, c], np.c_[a, c, d]]


def test_a_face_costs_by_how_far_it_is_drawn_out_and_a_step_never_goes_too_far():
    times, e = np.linspace(-1, 4, 60), 1e-6

    def cost(t):
        over = np.clip(t - 1 - elastic.FREE, 0, elastic.MOST)
        tight = np.maximum(elastic.LEAST - t, 0)
        return (1 + elastic.STIFF * over**2) * (t - elastic.REST) ** 2 + elastic.FIRM * tight**2

    slope, firm = elastic._cost(times)
    assert np.allclose(slope, (cost(times + e) - cost(times - e)) / (2 * e), atol=1e-4)
    assert (np.diff(slope) <= 2 * np.maximum(firm[1:], firm[:-1]) * np.diff(times) + 1e-9).all()
    assert elastic._cost(2.5)[0] > 4 * elastic._cost(1.6)[0]  # drawn out further and further it gives less and less


def test_what_a_face_asks_for_draws_it_together_and_turns_it_back():
    V, F = _flat(2)
    sheet, out = elastic.Sheet(V, F), np.tile([[0.0, 0.0, 1.0]], (2, 1))
    slopes = sheet.slopes @ (V * [2.5, 1, 1])
    _, asked = sheet.asked(slopes, out)
    long, wide = (np.abs(asked[:, k]).max() / np.abs(slopes[:, k]).max() for k in (0, 1))
    assert long < 1 and abs(wide - elastic.REST) < 0.1
    turned = sheet.slopes @ (V * [-1, 1, 1])  # lying inside out
    firm, asked = sheet.asked(turned, out)
    assert (np.cross(asked[0::2], asked[1::2])[:, 2] > 0).all()
    assert (firm > 5 * sheet.asked(turned)[0]).all()  # and that counts for more, or small ones stay so


def test_drawn_out_between_two_ends_every_face_takes_its_share_whatever_its_size():
    # as in the armpit, where the faces of the closed fold are small: evened out in space they were drawn out most
    V, F = _flat(9)
    V[:, 0] = np.sign(V[:, 0] - 0.04) * np.abs(V[:, 0] - 0.04) ** 1.8 / 0.04**0.8 + 0.04  # small in the middle
    sheet = elastic.Sheet(V, F)
    ends = (V[:, 0] < 1e-9) | (V[:, 0] > 0.08 - 1e-9)
    x = V * [1.6, 1, 1]
    x[~ends, 0] = V[~ends, 0] * 1.3
    for _ in range(60):
        firm, asked = sheet.asked(sheet.slopes @ x)
        rate = np.repeat(firm * sheet.area, 2)
        A = (sheet.slopes.T @ sheet.slopes.multiply(rate[:, None]).tocsr()).tocsr()
        b = sheet.slopes.T @ (rate[:, None] * asked)
        x[~ends] = spsolve(A[~ends][:, ~ends].tocsc(), b[~ends] - A[~ends][:, ends] @ x[ends])
    along = np.linalg.norm((sheet.slopes @ x).reshape(-1, 2, 3), axis=2).max(axis=1)
    assert along.max() / along.min() < 1.25
