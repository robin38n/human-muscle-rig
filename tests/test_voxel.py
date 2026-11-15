import numpy as np

from pipeline import meshops, voxel
from tests.shapes import box, sphere

H = 0.002


def test_voxelize_matches_mesh_volume():
    V, F = sphere(radius=0.05)
    grid = voxel.Grid.around(V.min(0), V.max(0), H)
    occ = voxel.voxelize(V, F, grid)
    assert abs(occ.sum() * H**3 / meshops.volume(V, F) - 1) < 0.02


def test_overlapping_components_count_as_union():
    a, b = box((0, 0, 0), (0.04, 0.04, 0.04)), box((0.02, 0, 0), (0.06, 0.04, 0.04))
    V, F = meshops.merge([a, b])
    grid = voxel.Grid.around(V.min(0), V.max(0), H)
    occ = voxel.voxelize(V, F, grid)
    assert abs(occ.sum() * H**3 / (0.06 * 0.04 * 0.04) - 1) < 0.03


def test_mesh_from_sdf_is_closed_and_keeps_volume():
    V, F = sphere(radius=0.05)
    grid = voxel.Grid.around(V.min(0), V.max(0), H)
    Vm, Fm = voxel.mesh(voxel.sdf(voxel.voxelize(V, F, grid), H), grid)
    assert meshops.edge_stats(Fm) == (0, 0)
    assert abs(meshops.volume(Vm, Fm) / meshops.volume(V, F) - 1) < 0.03
    assert np.abs(np.linalg.norm(Vm, axis=1) - 0.05).max() < 1.5 * H


def test_grids_share_one_lattice():
    a = voxel.Grid.around((0.0, 0.0, 0.0), (0.01, 0.01, 0.01), H)
    b = voxel.Grid.around((0.004, 0.004, 0.004), (0.02, 0.02, 0.02), H)
    u = voxel.Grid.union([a, b])
    block = np.ones(b.shape, bool)
    target = np.zeros(u.shape, bool)
    voxel.paste(target, u, block, b)
    assert target[b.slices_in(u)].all() and target.sum() == block.sum()
    assert np.allclose(u.world(np.subtract(b.lo, u.lo)), b.world((0, 0, 0)))


def test_surface_voxels_cover_a_sheet_thinner_than_a_voxel():
    h = 0.01
    V, F = box((-0.1, -0.1, 0.0211), (0.1, 0.1, 0.0239))  # 2.8 mm thick, between two layers of voxel centres
    grid = voxel.Grid.around(V.min(0), V.max(0), h)
    assert not voxel.voxelize(V, F, grid).any()
    sheet = voxel.surface(V, F, grid)
    assert sheet.any(axis=2)[5:-5, 5:-5].all()  # no hole anywhere under the sheet
