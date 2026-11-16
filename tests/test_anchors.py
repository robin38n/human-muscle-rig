import numpy as np
import pytest

from pipeline import anchors, pose
from pipeline.anchors import PIN, Anchor
from pipeline.pose import Target
from tests.shapes import tiny_model

X, Y = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
REST = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
HAND = Anchor("hand", joint=2, offset=(0.0, 0.3, 0.0))  # the top of the column, at y = 0.9
FOOT = Anchor("foot", joint=0)  # the root joint, at the origin
BASE = Anchor("base", region=(0,))  # the lower part of the column, bound to the root joint


def place(q=REST, **more):
    m = tiny_model()  # a column from y = 0 to 0.9 on joints at y = 0, 0.3 and 0.6
    return pose.placement(m.skeleton, m.layers, q, **more)


def bent(degrees):
    q = REST.copy()
    q[1] = pose.quat((1, 0, 0), degrees)
    return q


def test_without_a_hold_the_figure_is_set_on_the_floor():
    m = tiny_model()
    q = REST.copy()
    q[0] = pose.quat((0, 0, 1), 180)
    assert np.allclose(place(q), pose.floor_offset(m.skeleton, m.layers, q))
    assert np.allclose(place(q, lift=0.2), [0, 1.1, 0], atol=1e-3)


def test_a_point_brings_the_anchor_there():
    assert np.allclose(place(held=[(HAND, Target("point", np.array([0.2, 2.0, -0.1])))]), [0.2, 1.1, -0.1])


def test_on_a_bar_the_figure_hangs_at_its_height_and_keeps_its_place_along_it():
    bar = Target("line", np.array([0.5, 2.0, 0.1]), X)
    assert np.allclose(place(held=[(HAND, bar)]), [0, 1.1, 0.1])
    assert np.allclose(place(held=[(HAND, bar)], near=(0.3, 9.0, 9.0)), [0.3, 1.1, 0.1])


def test_a_plane_holds_a_point_or_the_lowest_part_of_a_region():
    top = Target("plane", np.array([5.0, 0.5, 5.0]), Y)  # the top of a box at y = 0.5
    assert np.allclose(place(held=[(HAND, top)]), [0, -0.4, 0])
    assert np.allclose(place(held=[(BASE, top)]), [0, 0.5, 0])
    # bent over at the middle joint, the root's part of the column still stands on it
    assert np.allclose(place(bent(120), held=[(BASE, top)]), [0, 0.5, 0])
    wall = Target("plane", np.array([0.0, 0.0, -0.3]), np.array([0.0, 0.0, 1.0]))
    assert np.allclose(place(held=[(BASE, wall), (BASE, top)]), [0, 0.5, -0.25])  # its back against the wall


def test_a_region_rests_only_on_a_plane():
    with pytest.raises(ValueError, match="only rest on a plane"):
        place(held=[(BASE, Target("line", np.zeros(3), X))])


def test_holds_that_a_translation_cannot_all_meet_share_what_is_left():
    m = tiny_model()
    held = [(HAND, Target("point", np.array([0.0, 2.0, 0.0]))), (FOOT, Target("point", np.array([0.0, 1.0, 0.0])))]
    root = place(held=held)  # hand and foot are 0.9 apart, their targets 1.0
    assert np.allclose(root, [0, 1.05, 0])
    off = anchors.misses(m.skeleton, m.layers, REST, root, held)
    assert np.isclose(off["hand"], 0.05) and np.isclose(off["foot"], 0.05)
    assert max(anchors.misses(m.skeleton, m.layers, REST, place(held=held[:1]), held[:1]).values()) < 1e-12


def clip(angles):
    m = tiny_model()
    return m, np.array([bent(a) for a in angles])


def test_a_clip_without_holds_is_set_on_the_floor_frame_by_frame():
    m, rotations = clip([0, 90, 180])
    lift = np.array([0.0, 0.1, 0.0])
    got = anchors.roots(m.skeleton, m.layers, rotations, lift)
    want = [pose.floor_offset(m.skeleton, m.layers, q, h) for q, h in zip(rotations, lift)]
    assert np.array_equal(got, want)


def test_a_hand_on_a_bar_stays_there_while_the_figure_bends():
    m, rotations = clip([0, 30, 60])
    bar = Target("line", np.array([0.0, 2.0, 0.0]), X)
    got = anchors.roots(m.skeleton, m.layers, rotations, np.zeros(3), [(0, {HAND: bar})])
    for q, root in zip(rotations, got):
        hand = HAND.at(m.skeleton, m.layers, pose.world_matrices(m.skeleton, q, root))
        assert np.allclose(hand, [0, 2.0, 0])
    assert got[2, 1] > got[0, 1]  # the bent column is shorter, so its root hangs higher


def test_a_pin_keeps_an_anchor_where_it_was_when_its_hold_began():
    m, rotations = clip([0, 30, 60, 30])
    bar = Target("line", np.array([0.0, 2.0, 0.0]), X)

    def hand(f, root):
        return HAND.at(m.skeleton, m.layers, pose.world_matrices(m.skeleton, rotations[f], root))

    # pinned from the start: the hand stays where the floor rule put it in the first frame
    got = anchors.roots(m.skeleton, m.layers, rotations, np.zeros(4), [(0, {HAND: PIN})])
    assert np.allclose(got[0], [0, 0, 0])
    assert all(np.allclose(hand(f, got[f]), [0, 0.9, 0]) for f in range(4))
    # on the bar first, pinned from frame 2 on: the pin takes the place the bar had left the hand in
    got = anchors.roots(m.skeleton, m.layers, rotations, np.zeros(4), [(0, {HAND: bar}), (2, {HAND: PIN})])
    assert all(np.allclose(hand(f, got[f]), [0, 2.0, 0]) for f in range(4))
    # a pin that goes on into the next hold is not taken anew
    again = anchors.roots(m.skeleton, m.layers, rotations, np.zeros(4), [(0, {HAND: PIN}), (2, {HAND: PIN})])
    assert np.allclose(again, anchors.roots(m.skeleton, m.layers, rotations, np.zeros(4), [(0, {HAND: PIN})]))
    # the foot let go and pinned anew stays where the hand's pin had brought it
    got = anchors.roots(m.skeleton, m.layers, rotations, np.zeros(4), [(0, {HAND: PIN}), (2, {FOOT: PIN})])
    assert np.allclose(got[3], got[2]) and not np.allclose(got[2], got[0])
