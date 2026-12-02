import numpy as np

from pipeline import bake, build, fixtures, patches, pose, rays, verify
from tests.shapes import armed_model, box, sphere


def test_rays_from_outside_meet_a_closed_surface_from_the_front_and_an_inward_one_from_behind():
    V, F = box((-0.1, -0.2, -0.05), (0.1, 0.2, 0.05))
    face, behind = rays.first_hits(V, F, (0.0, 0.0, -1.0), 0.01)
    assert 15 * 35 <= len(face) <= 21 * 41 and not behind.any()  # about one ray per 10 mm square of the front
    assert (np.cross(V[F[face, 1]] - V[F[face, 0]], V[F[face, 2]] - V[F[face, 0]])[:, 2] > 0).all()  # the front's
    back, hit, front = rays.see_through(V, F[:, ::-1])
    assert back == hit > 0 and not front.any()


def test_a_face_inside_another_is_never_seen_and_shows_as_see_through_where_the_outer_one_has_a_hole():
    S, E = sphere(0.2)
    W, G = box((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05))
    V, F = np.concatenate([S, W]), np.concatenate([E, G + len(S)])
    seen = rays.seen(V, F)
    assert seen[: len(E)].mean() > 0.95 and not seen[len(E) :].any()
    assert rays.see_through(V, F)[0] == 0
    capped = E[S[E].mean(axis=1)[:, 2] < 0.15]  # a cap cut off the front of the sphere
    back, hit, _ = rays.see_through(V, np.concatenate([capped, G + len(S)]))
    assert 0 < back < hit  # through the hole: the sphere's inside, from behind


def test_a_motion_file_measures_the_rays_of_each_posing_of_the_body_once_however_many_frames_hold_it(monkeypatch):
    m = armed_model()
    sk = m.skeleton

    def reach(degrees):
        q = np.tile(pose.IDENTITY, (len(sk.names), 1))
        q[sk.index("arm_r")] = pose.quat((1, 0, 0), degrees)
        return q

    frames = {"start": reach(0), "top": reach(60), "hold 1": reach(60), "hold 2": reach(60), "back": reach(0)}
    measured, measure = [], rays._measure
    monkeypatch.setenv("PIPELINE_JOBS", "1")  # the calls are counted in this process
    monkeypatch.setattr(rays, "_measure", lambda item: measured.append(1) or measure(item))
    counts = bake.rays_from_outside({"full": m, "lite": m}, frames)
    assert len(measured) == 2 * 2  # both models, the two postures
    V, J, W, F = rays.joined(m)
    for variant in counts:
        for name, q in frames.items():
            posed = pose.skin(V, J, W, pose.skin_matrices(sk, pose.world_matrices(sk, q)))
            assert counts[variant][name] == rays.see_through(posed, F)[:2]


def test_a_closed_surface_passes_and_a_hole_a_pinch_or_a_turned_face_are_named():
    V, F = box((0, 0, 0), (1, 1, 1))
    assert verify.closed_manifold(V, F)[0] == []
    assert verify.closed_manifold(V, F[1:])[0] == ["3 open and 0 non-manifold edges"]
    turned = F.copy()
    turned[0] = turned[0, ::-1]
    assert "faces turned against their neighbours" in verify.closed_manifold(V, turned)[0]
    W, G = box((1, 1, 1), (2, 2, 2))  # touches the first box at one corner only
    problems = verify.closed_manifold(np.concatenate([V, W]), np.concatenate([F, G + len(V)]))[0]
    assert problems == ["1 vertices where the faces meet in more than one fan"]
    assert verify.closed_manifold(V, F[:, ::-1])[0] == ["turned inwards"]


def test_see_through_is_limited_in_poses_and_clip_frames_and_only_reported_in_the_sweeps():
    kinds = {"pose": ["pose a"], "clip frame": ["c frame 0", "c frame 1"], "range sweep": ["sweep s"]}
    counts = {"pose a": (1, 10_000), "c frame 0": (0, 10_000), "c frame 1": (3, 10_000), "sweep s": (90, 10_000)}
    ok, detail = verify.check_see_through(counts, kinds, "full")
    assert ok and "2 clip frames at most 0.030% (c frame 1)" in detail and "1 range sweeps at most 0.900%" in detail
    counts["c frame 1"] = (20, 10_000)
    assert verify.check_see_through(counts, kinds, "lite")[0]
    ok, detail = verify.check_see_through(counts, kinds, "full")
    assert not ok and detail.startswith("c frame 1: 0.200% of the rays (limit 0.16%)")


def test_a_patch_takes_the_highlight_of_its_covering_or_deep_structure_in_the_normal_view_only_the_coverings_else():
    cell_of = {"cover_r": 100, "deep_r": 120, "other_r": 140}
    listed = [{"cell": 334, "covering": "cover_r", "deep": ["deep_r"]}]
    assert fixtures.painted([120], listed, cell_of, "normal") == [120, 334]
    assert fixtures.painted([120], listed, cell_of, "xray") == [120]
    assert fixtures.painted([100], listed, cell_of, "isolate") == [100, 334]
    assert fixtures.painted([140], listed, cell_of, "normal") == [140]


def test_the_metadata_lists_the_patches_of_both_variants_once_in_the_order_of_the_patch_list():
    cells = [c.cell + side for entry in patches.load() for c in entry.covering for side in (0, 1)]
    full = [{"cell": c, "variants": ["full", "lite"]} for c in cells if c not in (348, 349)]
    lite = [{"cell": c, "variants": ["lite"] if c in (348, 349) else ["full", "lite"]} for c in cells]
    listed = build.listed_patches({"full": full, "lite": lite})
    assert [p["cell"] for p in listed] == cells
    assert [p["variants"] for p in listed if p["cell"] in (348, 349)] == [["lite"], ["lite"]]
