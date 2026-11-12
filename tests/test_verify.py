import numpy as np

from pipeline import verify


def test_highlight_fraction_counts_red_also_under_the_xray_veil():
    image = np.full((10, 10, 3), (150, 152, 158), np.uint8)  # muscle grey
    image[:3] = (214, 48, 38)  # the highlight colour
    image[3:5] = (167, 58, 52)  # the same under a 22 % grey veil
    image[5:6] = (232, 226, 205)  # bone
    assert verify.highlight_fraction(image) == 0.5
