import pickle

import numpy as np
import pytest

from pipeline.checks import everywhere
from pipeline.paths import BODIES, build_of
from tests.test_places import BENEATH, BENT, FAR, along, made, muscle, over_the_joint, pitted, sheet, swelling, table


def judged(*parts, spec=None, limits=None):
    asked = table("bent", 1, spec)
    asked["everywhere"] |= {"others": {"creased": 0.1, "stretched": 0.1}, "limits": limits or {}}
    return everywhere.check_everywhere(made(*parts), asked)


def test_each_view_has_its_opposite_to_the_last_bit_so_the_two_share_their_rays():
    views = everywhere.Muscles(made(BENEATH)).views
    assert len(views) == 8 and all(np.array_equal(view, -other) for view, other in zip(views, views[4:]))


def test_a_pit_in_any_muscle_is_found_where_one_can_see_it():
    ok, detail = judged(muscle("a", sheet(0.08, swelling)), BENEATH)
    assert ok, detail
    pit = muscle("a", sheet(0.08, pitted))
    ok, detail = judged(pit, BENEATH)
    assert not ok and "a creased " in detail, detail
    ok, detail = judged(pit, *(muscle("cover", sheet(0.1, depth)) for depth in (0.02, -0.02)))
    assert ok, detail


def ridge(way):
    return sheet(0.08, lambda across, up: -0.5 * way * abs(across))


def flap(across, up):
    return 0.008 * np.exp(-((across / 0.002) ** 2))


@pytest.mark.parametrize("spoilt", [ridge(-1), sheet(0.08, flap)], ids=["a fold inwards", "a flap standing up"])
def test_the_rim_of_a_muscle_at_rest_is_no_crease_but_a_fold_or_a_flap_is(spoilt):
    ok, detail = judged(muscle("a", ridge(1)))
    assert ok, detail
    ok, detail = judged(muscle("a", spoilt))
    assert not ok and "a creased " in detail, detail


@pytest.mark.parametrize("angle", [60, -60], ids=["one way", "the other way"])
def test_a_fold_that_a_pose_makes_is_a_crease_either_way(angle):
    bent = {"j1": {"flexion": angle}}
    ok, detail = judged(muscle("a", sheet(0.08), along), spec=bent)
    assert ok, detail
    ok, detail = judged(muscle("a", sheet(0.08), over_the_joint), spec=bent)
    assert not ok and "a creased " in detail, detail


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
