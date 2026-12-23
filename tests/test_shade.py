import pickle

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pipeline import geometry, meshops, model, rays, shade
from pipeline.paths import BUILD
from tests.shapes import box

# share of a sheet's faces seen at rest and more than AWAY from another structure seen that its border line darkens
# by more than DARK (ADR 23); with the lattice's lines through the sheet, before the lines were kept to the outside,
# 17.8 % and 4.5 %
SHEETS = {"iliotibial_tract": 0.06, "thoracolumbar_fascia": 0.055}
AWAY = 0.01
DARK = 0.25


def _fine(V, F, rounds=4):
    """The mesh with every triangle split into four, `rounds` times."""
    V, F = np.asarray(V, np.float64), np.asarray(F, np.int64)
    for _ in range(rounds):
        mid = (V[F] + V[np.roll(F, -1, axis=1)]) / 2  # the midpoint of each face's edge from each corner
        V = np.concatenate([V, mid.reshape(-1, 3)])
        V, inverse = np.unique(np.round(V, 9), axis=0, return_inverse=True)
        n = len(inverse) - len(F) * 3
        c, m = inverse[:n][F], inverse[n:].reshape(-1, 3)
        F = np.concatenate([np.stack([c[:, 0], m[:, 0], m[:, 2]], 1), np.stack([m[:, 0], c[:, 1], m[:, 1]], 1),
                            np.stack([m[:, 2], m[:, 1], c[:, 2]], 1), m])  # fmt: skip
    return V, F


def _merged(*parts):
    V = np.concatenate([p[0] for p in parts]).astype(np.float64)
    offsets = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    F = np.concatenate([p[1] + o for p, o in zip(parts, offsets)]).astype(np.int64)
    code = np.concatenate([np.full(len(p[0]), k) for k, p in enumerate(parts)])
    return V, F, code


def test_hidden_by_a_sheet_over_it_and_inside_another():
    block = box((-0.05, -0.05, -0.05), (0.05, 0.05, 0.0))
    sheet = box((-0.03, -0.03, 0.002), (0.03, 0.03, 0.005))  # 2 mm over the block's top
    inner = box((-0.01, -0.01, -0.012), (0.01, 0.01, -0.008))  # inside the block, 8 mm under its top
    V, F, code = _merged(block, sheet, inner)
    # the block's top under the sheet and beside it, the sheet's top, the inner box's top inside the block
    points = np.array([[0.0, 0.0, 0.0], [0.045, 0.045, 0.0], [0.0, 0.0, 0.005], [0.0, 0.0, -0.008]])
    normals = np.tile([0.0, 0.0, 1.0], (4, 1))
    own = np.array([0, 0, 1, 2])
    assert shade.hidden(points, normals, own, V, F, code[F[:, 0]]).tolist() == [True, False, False, True]


def test_lines_kept_near_another_structure_outside():
    """A line beneath a sheet does not darken the sheet's top; one beside another structure's outside stays."""
    block = _fine(*box((-0.05, -0.05, -0.05), (0.05, 0.05, 0.0)))
    sheet = _fine(*box((-0.03, -0.03, 0.0), (0.03, 0.03, 0.004)))
    V, F, code = _merged(block, sheet)
    N = meshops.vertex_normals(V, F)
    density = np.zeros((8, 8, 8), np.float32)  # all free: every vertex sees out
    grid = type("Grid", (), {"index": staticmethod(lambda p: np.zeros_like(p))})()
    line = np.ones(len(V))
    kept = shade.seen_lines(V, N, F, code, line, np.ones(len(V), bool), density, grid, np.zeros(len(V), bool))
    rim = np.abs(V[:, :2]).max(1)  # distance from the middle across, in x or y
    sheet_top = (code == 1) & (V[:, 2] == 0.004)
    assert np.all(kept[sheet_top & (rim < 0.02)] == 0)  # 1 cm and more from the block's top beside the sheet
    assert np.all(kept[sheet_top & (rim > 0.029)] == 1)  # its edge, beside the block's top
    block_top = (code == 0) & (V[:, 2] == 0.0)
    assert np.all(kept[block_top & (rim > 0.031) & (rim < 0.033)] == 1)  # the block's top beside the sheet
    assert np.all(kept[block_top & (rim < 0.029)] == 1)  # under the sheet: hidden, as it was
    assert np.all(kept[(code == 0) & (V[:, 2] == -0.05)] == 0)  # the bottom: no other structure near


def test_what_a_pose_uncovers_is_lighter_and_nothing_else():
    """A plate close over a block at rest that a pose takes off it: the block's top under it sees more of the sky."""
    block, plate = (
        _fine(*box((-0.08, 0.0, -0.05), (-0.01, 0.05, 0.05))),
        _fine(*box((-0.08, 0.053, -0.05), (-0.01, 0.06, 0.05))),
    )
    parts = [(V, meshops.vertex_normals(V, F), F, np.full((len(V), 1), k), np.ones((len(V), 1)))
             for k, (V, F) in enumerate((block, plate))]  # fmt: skip
    still, lifted = np.tile(np.eye(4), (2, 1, 1)), np.tile(np.eye(4), (2, 1, 1))
    lifted[1, 1, 3] = 0.15
    assert max(more.max() for more in shade.freed(parts, [still])) < 1e-6
    more, _ = shade.freed(parts, [still, lifted])
    V = block[0]
    top = (V[:, 1] > 0.0499) & (np.abs(V[:, 0] + 0.045) < 0.02) & (np.abs(V[:, 2]) < 0.03)
    bottom = V[:, 1] < 1e-6
    assert more[top].min() > 0.2 and more[bottom].max() < 0.02


@pytest.fixture(scope="module")
def built():
    if not (BUILD / "model.pkl").exists():
        pytest.skip("build the model first")
    m = pickle.loads((BUILD / "model.pkl").read_bytes())
    grid, label, *_ = geometry.load_body()
    return m, grid, shade.density(label > 0)


def test_no_lines_through_sheets(built):
    """The iliotibial tract and the thoracolumbar fascia show no lines away from their edges: the lines of the muscles
    beneath do not reach through them (ADR 23)."""
    m, grid, density = built
    sid = {i.cell: i.structure.id for i in m.instances}
    codes = {s: k for k, s in enumerate(sorted(set(sid.values())))}
    layers = list(m.layers.values())
    offsets = np.cumsum([0] + [len(layer.V) for layer in layers[:-1]])
    V = np.concatenate([layer.V for layer in layers]).astype(np.float64)
    N = np.concatenate([layer.N for layer in layers]).astype(np.float64)
    F = np.concatenate([layer.F.astype(np.int64) + o for layer, o in zip(layers, offsets)])
    code = np.concatenate([[codes[sid[int(c)]] for c in layer.cell] for layer in layers]).astype(np.int64)
    ao = np.concatenate([layer.occlusion for layer in layers]).astype(np.float64)
    seen = rays.seen(V, F, step=0.002)
    points, face, _ = shade._samples(V, F[seen])
    owner = code[F[seen][face, 0]]
    area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2
    shares = {}
    for name in SHEETS:
        mine = code == codes[name]
        alone = np.ones(len(V))  # the occlusion alone, without the line
        alone[mine] = shade.occlusion(V[mine], N[mine], density, grid) ** model.AO_GAMMA
        line = np.clip((1 - ao / np.maximum(alone, 1e-9)) / model.BORDER_STRENGTH, 0, 1)
        faces = np.flatnonzero(seen & mine[F[:, 0]])
        away = faces[cKDTree(points[owner != codes[name]]).query(V[F[faces]].mean(1))[0] > AWAY]
        dark = line[F[away]].mean(1) > DARK
        shares[name] = area[away][dark].sum() / area[away].sum()
    print({name: round(share, 4) for name, share in shares.items()})
    assert all(shares[name] <= limit for name, limit in SHEETS.items()), shares
