import json

import numpy as np
import pytest

from pipeline import jsontext

EDGES = [0.0, -0.0, 1.0, -1.5, 100.0, 1e-4, 1e-5, -9.99999e-5, 0.1, 1 / 3, 1e7, 1e8, 123456789.125, 1e15, 1e16, 1e22]
EDGES += [1.2345e-7, 5e-324, 1.7976931348623157e308, 2.2250738585072014e-308, float("nan"), float("inf"), -float("inf")]


def numbers(rng, many=20000):
    bits = rng.integers(0, 2**64, many, np.uint64).view(np.float64)
    spread = rng.normal(size=many) * 10.0 ** rng.integers(-12, 20, many)
    rounded = [np.round(rng.normal(size=many) * 10.0 ** rng.integers(-3, 10, many), places) for places in range(10)]
    single = np.round(rng.normal(size=many).astype(np.float32), 6).astype(np.float64)
    return np.concatenate([EDGES, bits, spread, single, *rounded])


def test_a_number_is_written_as_python_writes_it():
    values = numbers(np.random.default_rng(3))
    assert jsontext.text(values) == json.dumps(values.tolist())


@pytest.mark.parametrize("shape", [(0,), (1,), (7,), (0, 4), (3, 0), (5, 4), (2, 3, 4)])
@pytest.mark.parametrize("separators", [None, (",", ":")])
def test_arrays_of_any_shape_are_written_as_their_lists(shape, separators):
    rng = np.random.default_rng(4)
    value = {
        "a": rng.normal(size=shape).round(5),
        "b": [rng.integers(-(2**62), 2**62, shape), "a string", 1.5, None],
        "c": rng.integers(0, 2**16, shape, np.uint16),
        "d": rng.normal(size=shape).astype(np.float32),
    }
    listed = json.dumps(value, default=np.ndarray.tolist, separators=separators)
    assert jsontext.dumps(value, separators) == listed


def test_a_long_array_that_is_written_again_is_written_as_it_is_then():
    values = np.arange(20000) / 7
    first = jsontext.text(values)
    assert jsontext.text(values.copy()) == first == json.dumps(values.tolist())
    values[-1] = 1.5
    assert jsontext.text(values) == json.dumps(values.tolist())
    assert jsontext.text(values.reshape(100, 200)) == json.dumps(values.reshape(100, 200).tolist())
    assert jsontext.text(values, tight=True) == json.dumps(values.tolist(), separators=(",", ":"))


def test_what_is_no_number_is_refused():
    with pytest.raises(KeyError):
        jsontext.text(np.array([True]))
    with pytest.raises(TypeError, match="set is not written as JSON"):
        jsontext.dumps({"a": {1}})
