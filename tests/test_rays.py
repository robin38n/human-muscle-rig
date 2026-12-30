import itertools

import numpy as np
import pytest

from pipeline import build, check_run, fixtures, gpu, judged, kept, native, parallel, patches, pose, rays, verify
from tests.shapes import armed_model, box, crossings_by_hand, first_hits_by_hand, sphere


def test_rays_from_outside_meet_a_closed_surface_from_the_front_and_an_inward_one_from_behind():
    V, F = box((-0.1, -0.2, -0.05), (0.1, 0.2, 0.05))
    face, behind = rays.first_hits(V, F, (0.0, 0.0, -1.0), 0.01)
    assert 15 * 35 <= len(face) <= 21 * 41 and not behind.any()
    assert (np.cross(V[F[face, 1]] - V[F[face, 0]], V[F[face, 2]] - V[F[face, 0]])[:, 2] > 0).all()
    back, hit, front = rays.see_through(V, F[:, ::-1])
    assert back == hit > 0 and not front.any()


def test_a_face_inside_another_is_never_seen_and_shows_as_see_through_where_the_outer_one_has_a_hole():
    S, E = sphere(0.2)
    W, G = box((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05))
    V, F = np.concatenate([S, W]), np.concatenate([E, G + len(S)])
    seen = rays.seen(V, F)
    assert seen[: len(E)].mean() > 0.95 and not seen[len(E) :].any()
    assert rays.see_through(V, F)[0] == 0
    capped = E[S[E].mean(axis=1)[:, 2] < 0.15]
    back, hit, _ = rays.see_through(V, np.concatenate([capped, G + len(S)]))
    assert 0 < back < hit


def test_a_small_hole_shows_the_same_share_wherever_the_rays_happen_to_lie():
    V, F = sphere(0.2)
    F = F[np.linalg.norm(V[F].mean(axis=1) - (0, 0, 0.2), axis=1) > 0.016]
    looks = [rays.see_through(V + at, F, fronts=False) for at in np.random.default_rng(0).uniform(0, rays.STEP, (8, 3))]
    shares = [back / hit for back, hit, _ in looks]
    assert min(shares) > rays.DOUBT and max(shares) - min(shares) < 0.0001


def _first_hits_by_lexsort(V, F, direction, step):
    found = crossings_by_hand(V, F, direction, step)
    first = first_hits_by_hand(found)
    return found.face[first], found.behind[first]


def test_the_first_hits_are_those_of_the_search_by_three_keys_and_come_from_one_integer_sort(monkeypatch):
    S, E = sphere(0.2)
    W, G = box((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05))
    V, F = np.concatenate([S, W]), np.concatenate([E[S[E].mean(axis=1)[:, 2] < 0.15], G + len(S)])
    B, H = box((0.3, -0.1, -0.1), (0.5, 0.1, 0.1))
    V, F = np.concatenate([V, B]), np.concatenate([F, H + len(V)])
    expected = {
        (tuple(d), step): _first_hits_by_lexsort(V, F, d, step)
        for d in (*rays.DIRECTIONS, (0.2, -0.7, 0.4)) for step in (0.01, 0.02, 0.1)
    }  # fmt: skip
    monkeypatch.setattr(np, "lexsort", lambda *_: pytest.fail("sorted by three keys"))
    for (d, step), (face, behind) in expected.items():
        got = rays.first_hits(V, F, d, step)
        assert np.array_equal(got[0], face) and np.array_equal(got[1], behind), (d, step)
    kinds = np.concatenate([behind for _, behind in expected.values()])
    assert kinds.any() and not kinds.all()


def test_opposite_directions_share_their_lines_and_see_what_each_sees_alone(monkeypatch):
    S, E = sphere(0.2)
    W, G = box((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05))
    V, F = np.concatenate([S, W]), np.concatenate([E[S[E].mean(axis=1)[:, 2] < 0.15], G + len(S)])
    alone = [rays.first_hits(V, F, d, 0.01) for d in rays.DIRECTIONS]
    laid, compiled = [], native.compiled

    def counted(*name):
        kernel = compiled(*name)
        return lambda *given: laid.append(1) or kernel(*given)

    monkeypatch.setattr(native, "compiled", counted)
    for (face, behind), (got, got_behind) in zip(alone, rays.looks(V, F, rays.DIRECTIONS, 0.01), strict=True):
        assert sorted(zip(got, got_behind)) == sorted(zip(face, behind))
    assert len(laid) == len(rays.DIRECTIONS) / 2


def test_the_build_measures_each_posing_of_the_body_once_however_many_frames_hold_it(monkeypatch, tmp_path):
    m = armed_model()
    sk = m.skeleton

    def reach(degrees):
        q = np.tile(pose.IDENTITY, (len(sk.names), 1))
        q[sk.index("arm_r")] = pose.quat((1, 0, 0), degrees)
        return q

    frames = {"start": reach(0), "top": reach(60), "hold 1": reach(60), "hold 2": reach(60), "back": reach(0)}
    measured, see_through = [], rays.see_through
    monkeypatch.setattr(rays, "see_through", lambda *args: measured.append(1) or see_through(*args))
    monkeypatch.setattr(kept, "build_of", lambda body: tmp_path)
    counts, seen, fronts = rays.measured({"full": m, "lite": m}, frames, log=lambda *_: None)
    assert len(measured) == 2 * 2
    V, J, W, F = rays.joined(m)
    for variant in counts:
        for name, q in frames.items():
            posed = pose.skin(V, J, W, pose.skin_matrices(sk, pose.world_matrices(sk, q)))
            back, hit, front = see_through(posed, F)
            assert counts[variant][name] == (back, hit)
            assert np.array_equal(np.unpackbits(fronts[variant][name], count=len(F)).astype(bool), front)
    rays.measured({"full": m, "lite": m}, frames, log=lambda *_: None)
    assert len(measured) == 2 * 2


def test_threads_that_cast_at_once_see_what_one_sees_alone_whatever_their_number(monkeypatch):
    m = armed_model()
    sk, surface = m.skeleton, pose.Surface(m)
    q = np.tile(pose.IDENTITY, (12, len(sk.names), 1))
    q[:, sk.index("arm_r")] = [pose.quat((1, 0, 0), 15 * k) for k in range(12)]
    stack = pose.skin_matrices(sk, pose.world_matrices(sk, q))
    monkeypatch.setattr(gpu, "_card", lambda: None)
    monkeypatch.setenv("PIPELINE_JOBS", "1")
    postures = list(surface.each(stack))
    expected = [rays.see_through(P, surface.faces) for P in postures]
    assert len({hit for _, hit, _ in expected}) > 1
    for jobs in ("2", "5"):
        monkeypatch.setenv("PIPELINE_JOBS", jobs)
        found = parallel.tmap(lambda P: rays.see_through(P, surface.faces), postures)
        for (back, hit, front), (its_back, its_hit, its_front) in zip(expected, found, strict=True):
            assert (back, hit) == (its_back, its_hit) and np.array_equal(front, its_front)


def test_a_motion_file_measures_the_rays_of_each_posing_of_the_body_once_however_many_frames_hold_it(monkeypatch):
    m = armed_model()
    sk = m.skeleton

    def reach(degrees):
        q = np.tile(pose.IDENTITY, (len(sk.names), 1))
        q[sk.index("arm_r")] = pose.quat((1, 0, 0), degrees)
        return q

    frames = {"start": reach(0), "top": reach(60), "hold 1": reach(60), "hold 2": reach(60), "back": reach(0)}
    measured, seen_through = [], judged.Figure.seen_through
    monkeypatch.setattr(
        judged.Figure, "seen_through", lambda own, stack: measured.append(len(stack)) or seen_through(own, stack)
    )
    counts = check_run.rays_from_outside(m, frames)
    assert measured == [2] and list(counts) == list(frames)
    V, J, W, F = rays.joined(m)
    for name, q in frames.items():
        posed = pose.skin(V, J, W, pose.skin_matrices(sk, pose.world_matrices(sk, q)))
        assert counts[name] == rays.see_through(posed, F)[:2]


def test_a_closed_surface_passes_and_a_hole_a_pinch_or_a_turned_face_are_named():
    V, F = box((0, 0, 0), (1, 1, 1))
    assert verify.closed_manifold(V, F)[0] == []
    assert verify.closed_manifold(V, F[1:])[0] == ["3 open and 0 non-manifold edges"]
    turned = F.copy()
    turned[0] = turned[0, ::-1]
    assert "faces turned against their neighbours" in verify.closed_manifold(V, turned)[0]
    W, G = box((1, 1, 1), (2, 2, 2))
    problems = verify.closed_manifold(np.concatenate([V, W]), np.concatenate([F, G + len(V)]))[0]
    assert problems == ["1 vertices where the faces meet in more than one fan"]
    assert verify.closed_manifold(V, F[:, ::-1])[0] == ["turned inwards"]


def test_see_through_is_limited_in_poses_and_clip_frames_and_only_reported_in_the_sweeps():
    kinds = {"pose": ["pose a"], "clip frame": ["c frame 0", "c frame 1"], "range sweep": ["sweep s"]}
    counts = {"pose a": (1, 10_000), "c frame 0": (0, 10_000), "c frame 1": (3, 10_000), "sweep s": (90, 10_000)}
    ok, detail = verify.check_see_through(counts, kinds)
    assert ok and "2 clip frames at most 0.030% (c frame 1)" in detail and "1 range sweeps at most 0.900%" in detail
    counts["c frame 1"] = (20, 10_000)
    ok, detail = verify.check_see_through(counts, kinds)
    assert not ok and detail.startswith("c frame 1: 0.200% of the rays (limit 0.16%)")
    kinds["clip frame"] += ["d frame 0"]
    counts |= {"c frame 0": (17, 10_000), "d frame 0": (18, 10_000)}
    detail = verify.check_see_through(counts, kinds)[1]
    over = "; ".join(f"{name}% of the rays (limit 0.16%)" for name in ("c frame 1: 0.200", "d frame 0: 0.180"))
    assert detail.startswith(f"{over}; 1 poses")


def test_a_patch_takes_the_highlight_of_its_covering_or_deep_structure_in_the_normal_view_only_the_coverings_else():
    cell_of = {"cover_r": 100, "deep_r": 120, "other_r": 140}
    listed = [{"cell": 334, "covering": "cover_r", "deep": ["deep_r"]}]
    assert fixtures.painted([120], listed, cell_of, "normal") == [120, 334]
    assert fixtures.painted([120], listed, cell_of, "xray") == [120]
    assert fixtures.painted([100], listed, cell_of, "isolate") == [100, 334]
    assert fixtures.painted([140], listed, cell_of, "normal") == [140]


def test_the_metadata_lists_the_patches_of_both_variants_once_in_the_order_of_the_patch_list():
    cells = [c.cell + side for entry in patches.load() for c in entry.covering for side in (0, 1)]
    both = ["full", "lite"]
    full = [{"cell": c, "variants": both, "faces": 9} for c in cells if c not in (348, 349)]
    lite = [{"cell": c, "variants": ["lite"] if c in (348, 349) else both, "faces": 9} for c in cells]
    listed = build.listed_patches({"full": full, "lite": lite})
    assert [p["cell"] for p in listed] == cells
    assert [p["variants"] for p in listed if p["cell"] in (348, 349)] == [["lite"], ["lite"]]
    lacking = [{**p, "faces": 0 if p["cell"] in (336, 348) else 9} for p in lite]
    listed = {p["cell"]: p["variants"] for p in build.listed_patches({"full": full, "lite": lacking})}
    assert listed[336] == ["full"] and listed[337] == both and 348 not in listed


def test_a_picture_shows_the_nearest_face_on_every_line_and_the_last_of_those_equally_near():
    rng = np.random.default_rng(5)
    V, F = rng.random((300, 3)) * [1, 1, 0.2], rng.integers(0, 300, (400, 3))
    V[:150, 2] = 0.1
    for d, by in itertools.product((rays.DIRECTIONS[4], rays.DIRECTIONS[7]), (0, -3, 2)):
        found = crossings_by_hand(V + by, F, d, 0.02)
        i, j = found.i - found.i.min(initial=0), found.j - found.j.min(initial=0)
        expected = np.full((i.max() + 1, j.max() + 1), -1)
        nearest_last = np.lexsort((found.face, ~found.first, -np.round(found.depth, 7)))
        expected[i[nearest_last], j[nearest_last]] = found.face[nearest_last]
        assert len(np.unique(expected)) > 100 and np.array_equal(rays.picture(V + by, F, d, 0.02), expected)
    assert (rays.picture(V, F[:0], rays.DIRECTIONS[0], 0.02) == -1).all()


def test_a_window_shows_the_nearest_face_how_far_it_is_and_which_side_and_leaves_out_what_is_beyond():
    square = np.array([[-9.0, -9, 0], [2.5, -9, 0], [2.5, 9, 0], [-9, 9, 0]])
    q = np.concatenate([square + [0, 0, 0.3], square + [4, 0, -0.2]])
    F = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]])
    face, depth, behind = rays.window(q, F, 9)
    beyond = np.arange(9) > 6
    assert (np.isin(face, (2, 3)) == ~beyond[:, None]).all() and (face[beyond] == -1).all()
    assert np.allclose(depth[~beyond], -0.2) and np.isinf(depth[beyond]).all() and not behind.any()
    face, depth, behind = rays.window(q, F[:2], 9)
    beyond = np.arange(9) > 2
    assert (face[~beyond] >= 0).all() and np.allclose(depth[~beyond], 0.3) and behind[~beyond].all()
    assert (rays.window(q, F[:0], 9)[0] == -1).all()
