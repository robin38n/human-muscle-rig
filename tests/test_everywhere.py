import pickle

import pytest

from pipeline.checks import everywhere
from pipeline.paths import BODIES, build_of
from tests.test_places import BENEATH, BENT, FAR, made, muscle, over_the_joint, pitted, sheet, swelling, table


def judged(*parts, spec=None, limits=None):
    asked = table("bent", 1, spec)
    asked["everywhere"] |= {"others": {"creased": 0.1, "stretched": 0.1}, "limits": limits or {}}
    return everywhere.check_everywhere(made(*parts), asked)


def test_a_pit_in_any_muscle_is_found_where_one_can_see_it():
    ok, detail = judged(muscle("a", sheet(0.08, swelling)), BENEATH)
    assert ok, detail
    pit = muscle("a", sheet(0.08, pitted))
    ok, detail = judged(pit, BENEATH)
    assert not ok and "a creased " in detail, detail
    ok, detail = judged(pit, *(muscle("cover", sheet(0.1, depth)) for depth in (0.02, -0.02)))
    assert ok, detail


def test_a_muscle_drawn_into_strings_is_found():
    ok, detail = judged(muscle("a", FAR), spec=BENT)
    assert ok, detail
    ok, detail = judged(muscle("a", FAR, over_the_joint), spec=BENT)
    assert not ok and "a stretched " in detail, detail


def test_a_muscle_has_its_own_limit_and_a_limit_needs_its_muscle():
    pit = muscle("a", sheet(0.08, pitted))
    ok, detail = judged(pit, limits={"a": {"creased": {"male": 100, "female": 0}}})
    assert ok, detail
    with pytest.raises(ValueError, match="no muscle 'gone'"):
        judged(pit, limits={"gone": {"creased": 1}})


@pytest.mark.parametrize("body", BODIES)
def test_the_muscles_stay_smooth_everywhere(body):
    stored = build_of(body) / "model.pkl"
    if not stored.exists():
        pytest.skip("build the model first")
    ok, detail = everywhere.check_everywhere(pickle.loads(stored.read_bytes()))
    assert ok, detail
