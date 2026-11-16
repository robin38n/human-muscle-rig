from pipeline import fixtures
from tests.shapes import tiny_clip, tiny_model


def test_a_clip_is_compared_at_the_times_it_lists_or_else_at_its_middle_frame():
    clip = tiny_clip(tiny_model(), frames=5)
    assert fixtures.sample_times(clip) == [2 / 30]
    assert fixtures.sample_times({**clip, "check_at": [0.0, 0.1]}) == [0.0, 0.1]
    reference = fixtures.reference(tiny_model(), [clip])
    assert [s["time"] for s in reference["jointSamples"]] == [2 / 30]
