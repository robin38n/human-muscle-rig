import numpy as np
import pytest
from scipy import ndimage

from pipeline import native


def _step_by_step(state, deep, nearest):
    out = np.zeros(state.shape, bool)
    for start in np.argwhere(deep):
        for axis, sign in ((0, -1), (1, 1), (1, -1), (2, 1), (2, -1)):
            cell = start.copy()
            cell[axis] += sign
            while 0 <= cell[axis] < state.shape[axis] and state[tuple(cell)] == 0:
                cell[axis] += sign
            if not 0 <= cell[axis] < state.shape[axis] or state[tuple(cell)] == 2:
                break
        else:
            end = np.array(np.unravel_index(nearest[tuple(start)], state.shape))
            length = np.linalg.norm(end - start)
            way = (end - start) / length
            out[tuple(start)] = any(
                state[tuple(np.round(start + way * step).astype(int))] == 1 for step in range(1, int(np.ceil(length)))
            )
    return out


@pytest.mark.parametrize("seed", range(4))
def test_what_is_shut_in_is_what_sees_no_way_out_and_has_tissue_on_the_way_to_it(seed):
    rng = np.random.default_rng(seed)
    blobs = ndimage.gaussian_filter(rng.random((17, 22, 19)), 1.2)
    state = np.where(blobs > np.quantile(blobs, 0.6), 1, 0).astype(np.uint8)
    state[rng.random(state.shape) < 0.002] = 2
    state[:, :, :2] = np.where(rng.random((17, 22, 2)) < 0.7, 2, state[:, :, :2])
    nearest = np.ravel_multi_index(
        ndimage.distance_transform_edt(state != 2, return_distances=False, return_indices=True), state.shape
    ).astype(np.int64)
    deep = (state == 0) & (rng.random(state.shape) < 0.9)
    expected = _step_by_step(state, deep, nearest)
    got = np.empty(state.shape, bool)
    native.compiled("cavity", "enclosed")(state, state.shape, deep, nearest, got)
    assert np.array_equal(got, expected) and (seed or expected.any())
