import struct
import zipfile

import numpy as np
from pxr import Usd, UsdGeom, UsdSkel

from pipeline import export_glb, export_usd, verify
from tests.shapes import INFO, tiny_clip, tiny_model


def test_glb_round_trip(tmp_path):
    m = tiny_model()
    clip = tiny_clip(m)
    path = tmp_path / "model.glb"
    export_glb.write(path, m, [clip], INFO)
    gltf, accessor = verify.read_glb(path)
    primitive = gltf["meshes"][0]["primitives"][0]
    layer = m.layers["muscles"]
    assert np.allclose(accessor(primitive["attributes"]["POSITION"]), layer.V)
    assert (accessor(primitive["attributes"]["JOINTS_0"]) == layer.joints).all()
    assert np.allclose(accessor(primitive["attributes"]["WEIGHTS_0"]), layer.weights)
    assert (accessor(primitive["indices"]).reshape(-1, 3) == layer.F).all()
    assert primitive["extras"] == {"layer": "muscles"}
    assert [gltf["nodes"][j]["name"] for j in gltf["skins"][0]["joints"]] == m.skeleton.names
    inverse_bind = accessor(gltf["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4)
    assert np.allclose(inverse_bind[2, 3, :3], -m.skeleton.positions[2])
    animation = gltf["animations"][0]
    assert animation["name"] == "bend"
    # every joint is keyed, plus the root translation
    assert len(animation["channels"]) == len(m.skeleton.names) + 1
    assert "BodyParts3D" in gltf["asset"]["extras"]["attribution"]


def test_glb_is_reproducible(tmp_path):
    m = tiny_model()
    for name in ("a.glb", "b.glb"):
        export_glb.write(tmp_path / name, m, [tiny_clip(m)], INFO)
    assert (tmp_path / "a.glb").read_bytes() == (tmp_path / "b.glb").read_bytes()


def test_usdz_structure_and_timeline(tmp_path):
    m = tiny_model()
    clip = tiny_clip(m)
    path = tmp_path / "model.usdz"
    _, starts = export_usd.write(str(path), m, [clip], INFO)
    assert starts == [2]  # frame 0 is the rest pose, then one empty frame
    stage = Usd.Stage.Open(str(path))
    assert UsdGeom.GetStageUpAxis(stage) == "Y" and stage.GetTimeCodesPerSecond() == 30
    assert stage.GetEndTimeCode() == 2 + len(clip["times"]) - 1
    skeleton = UsdSkel.Skeleton(stage.GetPrimAtPath("/Figure/Rig/Skel"))
    assert list(skeleton.GetJointsAttr().Get()) == ["j0", "j0/j1", "j0/j1/j2"]
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Figure/Rig/Muscles"))
    assert np.allclose(np.array(mesh.GetPointsAttr().Get()), m.layers["muscles"].V)
    st = np.array(UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st").Get())
    assert np.allclose(st[:, 1], 1 - m.layers["muscles"].UV[:, 1])  # v is flipped for USD
    animation = UsdSkel.Animation(stage.GetPrimAtPath("/Figure/Rig/Skel/Clips"))
    rest = animation.GetRotationsAttr().Get(0)
    assert np.isclose(rest[1].GetReal(), 1.0)
    bent = animation.GetRotationsAttr().Get(2 + 4)
    assert np.isclose(bent[1].GetReal(), np.cos(np.radians(40) / 2))


def test_clip_only_usdz_starts_at_time_zero(tmp_path):
    m = tiny_model()
    clip = tiny_clip(m)
    path = tmp_path / "clip.usdz"
    _, starts = export_usd.write(str(path), m, [clip], INFO, rest_frame=False)
    stage = Usd.Stage.Open(str(path))
    assert starts == [0] and stage.GetEndTimeCode() == len(clip["times"]) - 1


def test_usdz_package_is_aligned_uncompressed_and_reproducible(tmp_path):
    m = tiny_model()
    for name in ("a.usdz", "b.usdz"):
        export_usd.write(str(tmp_path / name), m, [tiny_clip(m)], INFO)
    data = (tmp_path / "a.usdz").read_bytes()
    assert data == (tmp_path / "b.usdz").read_bytes()
    with zipfile.ZipFile(tmp_path / "a.usdz") as archive:
        for entry in archive.infolist():
            assert entry.compress_type == zipfile.ZIP_STORED
            name_len, extra_len = struct.unpack_from("<HH", data, entry.header_offset + 26)
            assert (entry.header_offset + 30 + name_len + extra_len) % 64 == 0
            assert entry.date_time == (1980, 1, 1, 0, 0, 0)
