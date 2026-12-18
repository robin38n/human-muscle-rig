import pickle
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import catalog, cover, meshops, model, pose, rays, subcutis
from pipeline.paths import BODIES, ROOT, build_of

from .shapes import box, sphere


def _layer(V, F, cell=504):
    """A layer of one mesh, rigid on joint 0."""
    n = len(V)
    weights = np.zeros((n, 4), np.float32)
    weights[:, 0] = 1
    return model.Layer("test", V.astype(np.float32), np.zeros((n, 3), np.float32), np.zeros((n, 2), np.float32),
                       np.zeros((n, 4), np.uint16), weights, F.astype(np.uint32), np.full(n, cell, np.uint16),
                       np.ones(n, np.float32))  # fmt: skip


def test_a_cover_hides_what_lies_within_it():
    shown, hit = cover.through(_layer(*sphere(0.2)), [_layer(*box((-0.1,) * 3, (0.1,) * 3))], np.eye(4)[None])
    assert hit > 1000 and shown == 0


def test_what_comes_out_of_a_cover_shows():
    shown, hit = cover.through(_layer(*sphere(0.2)), [_layer(*box((-0.1,) * 3, (0.1, 0.3, 0.1)))], np.eye(4)[None])
    assert 0 < shown < hit


def test_the_cover_layers_and_their_cells():
    assert catalog.COVER == ("fat", "skin")
    structures = [s for s in catalog.load() if s.layer in catalog.COVER]
    for s in structures:
        lo, hi = catalog.CELL_RANGES[s.layer]
        assert lo <= s.cell < hi and s.side == "midline" and s.variants == ("full",)
    skin = [s for s in structures if s.layer == "skin"]
    assert len(skin) == 1 and skin[0].parts[0].element == "FJ2810"
    fat = [s.id for s in structures if s.layer == "fat"]
    assert fat == [sid for sid, _ in subcutis.depots()]  # every depot a structure, in the file's order


def test_every_segment_lies_in_one_depot_or_has_no_fat():
    covered = [k for _, segs in subcutis.depots() for k in segs]
    assert len(covered) == len(set(covered))
    bare = {subcutis.SEGMENTS[k] for k in set(range(len(subcutis.SEGMENTS))) - set(covered)}
    assert bare == {"head", "hand", "foot"}


@pytest.mark.parametrize("body", BODIES)
def test_local_fat_pattern_preserves_the_mean_by_area(body):
    spine = ["spine_01", "spine_02", "spine_03", "spine_05"]
    sk = SimpleNamespace(body=body, index=spine.index, positions=np.array([[0, y, 0] for y in range(4)]))
    front, rear, right, left = (0, 0, 1), (0, 0, -1), (-1, 0, 0), (1, 0, 0)
    V = np.array([[-1, 0, 0], [-1, 3, 0], [-1, 0, 0], [-1, 0, 0], [1, 0, 0], [1, 0, 0]])
    N = np.array([front, rear, right, left, left, right])
    area = np.arange(1, len(V) + 1)
    for name in ("upper_arm", "thigh", "chest", "abdomen", "back"):
        seg = np.full(len(V), subcutis.SEGMENTS.index(name))
        dermis, fat = subcutis.targets(V, N, area, seg, sk)
        assert np.allclose(dermis * 1000, subcutis.load(body)["skin"][name])
        assert np.isclose(np.average(fat, weights=area) * 1000, subcutis.literature_fat(name, body))
        assert np.allclose(fat[2:4], fat[4:])  # lateral and medial on each side
        if name == "upper_arm":
            assert fat[1] > fat[0]  # triceps and biceps
        elif name == "thigh":
            assert fat[3] > fat[2]  # medial and lateral
        elif name == "chest":
            assert (fat[0] > fat[2]) == (body == "female")
        else:
            assert fat[0] > fat[1]  # lower and upper


def test_blending_does_not_jump_across_a_fold():
    V, F = box((0, 0, 0), (0.01, 0.01, 0.01))
    points = np.vstack([V, V + [0.0101, 0, 0]])  # two surfaces 0.1 mm apart
    faces = np.vstack([F, F + len(V)])
    value = np.repeat([0.0, 1.0], len(V))
    assert np.allclose(cover._diffuse(points, faces, value, 0.03), value)
    value[0] = 1
    mixed = cover._diffuse(points, faces, value, 0.03)
    assert np.all((0 < mixed[: len(V)]) & (mixed[: len(V)] < 1))
    assert np.allclose(mixed[len(V) :], 1)


def test_neighbouring_depots_share_the_same_triangles_on_a_curved_wall():
    outer = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    inner = outer - [0, 0, 0.1]
    inner[2, 0] += 0.05  # the four corners along the common edge (0, 2) are not coplanar
    N = np.tile([0, 0, 1], (4, 1))

    def wall(face):
        V, _, F, source = cover._shell(outer, inner, np.array([face]), N, N)
        common = F[np.isin(source[F], [0, 2]).all(axis=1)]
        assert len(common) == 2
        return {frozenset(map(tuple, tri)) for tri in V[common]}

    assert wall([0, 1, 2]) == wall([0, 2, 3])


@pytest.fixture(scope="module", params=BODIES)
def built(request):
    path = build_of(request.param) / "cover.pkl"
    if not path.exists():
        pytest.skip(f"build the {request.param} cover first")
    return pickle.loads(path.read_bytes())


def test_closed_mirrored_layers(built):
    assert list(built.layers) == list(catalog.COVER)
    for name, layer in built.layers.items():
        V, F = layer.V.astype(np.float64), layer.F.astype(np.int64)
        assert meshops.edge_stats(F) == (0, 0), name
        assert meshops.volume(V, F) > 0, name
        assert np.allclose(np.linalg.norm(layer.N, axis=1), 1), name
        assert np.allclose(layer.weights.sum(axis=1), 1, atol=1e-5), name
        W = np.zeros((len(V), len(built.skeleton.names)))
        np.add.at(W, (np.arange(len(V))[:, None], layer.joints), layer.weights)
        for cell in np.unique(layer.cell):  # each structure its own mirror image (depots share their edges' places)
            here = layer.cell == cell
            mirror = cover.lite.mirror_map(V[here])
            assert np.allclose(W[here], W[here][mirror][:, built.skeleton.mirror], atol=1e-6), cell
    skin = built.layers["skin"]
    assert len(skin.F) <= cover.SKIN_TRIANGLES * 1.01
    assert len(np.unique(meshops.components(skin.F.astype(np.int64), len(skin.V)))) == 1
    # A closed triangular surface has 3F/2 edges. An accidental bridge between fingers or under an arm
    # leaves a tunnel even if every edge has two faces.
    assert len(skin.V) - len(skin.F) // 2 == 2


def test_the_fitted_depots_stay_near_their_regional_targets(built):
    fat = built.layers["fat"]
    for k, (sid, segs) in enumerate(subcutis.depots()):
        here = fat.cell == catalog.CELL_RANGES["fat"][0] + k
        V = fat.V[here].astype(np.float64)
        n = len(V) // 2
        thick = np.linalg.norm(V[:n] - V[n:], axis=1) * 1000
        values = [subcutis.literature_fat(subcutis.SEGMENTS[s], built.skeleton.body) for s in segs]
        assert min(values) * 0.5 < np.median(thick) < max(values) * 1.5, (sid, np.median(thick), values)
        assert thick.min() > 0.2, sid  # also at the cut edges of the compressed layer
        for field in (fat.joints, fat.weights):
            outer, inner = np.split(field[here], 2)
            assert np.array_equal(outer, inner), sid


@pytest.fixture(scope="module")
def beneath(built):
    path = build_of(built.skeleton.body) / "model.pkl"
    if not path.exists():
        pytest.skip("build the underlying model first")
    return pickle.loads(path.read_bytes())


def test_the_skin_covers_the_model_and_the_fat_at_rest(built, beneath):
    identity = np.tile(np.eye(4), (len(beneath.skeleton.names), 1, 1))
    shown, hit = cover.through(built.layers["skin"], [built.layers["fat"], *beneath.layers.values()], identity)
    assert shown / hit < 1e-4, f"{shown} of {hit} rays meet something else before the skin"


def test_raising_the_arms_does_not_pull_a_strip_of_skin_up_from_the_flank(built, beneath):
    sk = built.skeleton
    if not pose.examples(sk.body).exists():
        pytest.skip("build the example poses first")
    q, _ = pose.Motion.of(beneath).local("arms_overhead")
    matrices = pose.skin_matrices(sk, pose.world_matrices(sk, q))
    skin = built.layers["skin"]
    moved = pose.skin(skin.V, skin.joints, skin.weights, matrices)
    i, j = cover._edges(skin.F)[0].T
    stretch = np.linalg.norm(moved[i] - moved[j], axis=1) / np.linalg.norm(skin.V[i] - skin.V[j], axis=1)
    # A bridge can be nearly edge-on to the camera. Check the long tail even when very few rays see a fold.
    assert np.quantile(stretch, 0.999) < 10
    shown, hit = cover.through(skin, [], matrices)
    assert shown / hit < 0.0005


def _check_intersections(body):
    import bpy  # noqa: F401  (registers mathutils)

    folder = build_of(body)
    layers = pickle.loads((folder / "cover.pkl").read_bytes()).layers
    V, _, _, F = rays.joined(pickle.loads((folder / "model.pkl").read_bytes()))
    inside = cover._tree(V, F)
    trees = {name: cover._tree(layer.V, layer.F) for name, layer in layers.items()}
    assert not trees["fat"].overlap(trees["skin"]), body
    for name, tree in trees.items():
        assert not tree.overlap(inside), (body, name)
        # Two depots have separate copies of their common rim and walls. Only faces sharing a point may meet.
        layer = layers[name]
        _, vertex = np.unique(layer.V, axis=0, return_inverse=True)
        for i, j in tree.overlap(tree):
            assert np.isin(vertex[layer.F[i]], vertex[layer.F[j]]).any(), (body, name, i, j)

    # Quantising both sides of a narrow gap can reintroduce crossings. Use the signed 14-bit position grid
    # of the compressed GLB, centred and scaled on the whole body.
    skin = layers["skin"].V.astype(float)
    centre = (skin.max(axis=0) + skin.min(axis=0)) / 2
    step = np.ptp(skin, axis=0).max() / (2 * (2**13 - 1))

    def rounded(points, faces):
        return cover._tree(np.rint((points - centre) / step) * step, faces)

    fat = layers["fat"]
    assert not rounded(fat.V, fat.F).overlap(rounded(V, F)), body


def test_no_intersecting_triangles_at_rest(built):
    # Blender and OpenUSD can load incompatible versions of the same DLL in a shared pytest process.
    if not (build_of(built.skeleton.body) / "model.pkl").exists():
        pytest.skip("build the underlying model first")
    code = "import sys; from tests.test_cover import _check_intersections; _check_intersections(sys.argv[1])"
    subprocess.run([sys.executable, "-c", code, built.skeleton.body], cwd=ROOT, check=True)


def test_every_segment_has_its_skin_and_its_fat():
    spec = subcutis.load()
    for name in subcutis.SEGMENTS:
        assert 1.0 < spec["skin"][name] < 3.5, name  # millimetres of epidermis and dermis
        assert 0 < subcutis.literature_fat(name) < 15, name
    assert subcutis.literature_fat("chest") == subcutis.literature_fat("abdomen") == spec["fat"]["front"]


def test_her_skin_and_fat_are_his_times_the_ratios():
    from pipeline import shape

    own = shape.load("female")["subcutis"]
    for name in subcutis.SEGMENTS:
        his, hers = subcutis.load("male")["skin"][name], subcutis.load("female")["skin"][name]
        assert np.isclose(hers, his * own["skin"].get(name, 1.0)), name
        ratio = subcutis.literature_fat(name, "female") / subcutis.literature_fat(name, "male")
        assert np.isclose(ratio, own["fat"].get(name, 1.0)), name
        assert 0.7 < own["skin"].get(name, 1.0) < 1.1 and 1.0 <= own["fat"].get(name, 1.0) < 3.0, name
