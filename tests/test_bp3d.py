import zipfile

from pipeline import bp3d, sources


def test_a_new_mesh_archive_cannot_reuse_the_previous_ones_elements(tmp_path, monkeypatch):
    monkeypatch.setattr(bp3d, "CACHE", tmp_path)
    monkeypatch.setattr(bp3d, "concepts", lambda: {"part": [("id", "part")]})
    path = tmp_path / "source.zip"
    monkeypatch.setattr(bp3d, "_archive", lambda: zipfile.ZipFile(path))
    for size in (10, 20):
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(
                f"{bp3d.ZIP_DIR}/part.obj",
                f"v 0 0 0\nv {size} 0 0\nv 0 10 0\nv 0 0 10\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 1 4 3\n",
            )
        monkeypatch.setitem(sources.SOURCES["bp3d_meshes"], "sha256", sources.sha256(path))
        vertices, _ = bp3d.load("part")
        assert vertices[:, 0].max() == size / 1000
