import numpy as np

from pipeline import shaping


def test_a_notch_in_the_middle_is_bridged_and_the_rest_stays():
    occ = np.zeros((60, 30, 20), bool)
    occ[5:55, 5:25, 8:14] = True
    occ[28:32, 12:16, 8:11] = False
    occ[10:14, 12:16, 8:11] = False
    whole = shaping.bridged(occ)
    assert whole[28:32, 12:16, 9:14].all()
    assert np.array_equal(whole[:26], occ[:26]) and np.array_equal(whole[34:], occ[34:])
