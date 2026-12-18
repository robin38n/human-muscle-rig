import modulefinder
import shutil
import zipfile
from pathlib import Path

import numpy as np

from pipeline import cache, trace


def test_sources_follow_imports_also_inside_functions():
    names = {path.stem for path in cache.sources("geometry")}
    assert {"geometry", "voxel", "lattice", "generate", "meshops", "parallel", "blender_ops"} <= names
    assert "verify" not in names


def test_sources_follow_subpackages_and_imports_from_levels_up(tmp_path, monkeypatch):
    files = {
        "stage.py": "from .sub import inner\nfrom . import flat\n",
        "flat.py": "from .sub.deeper import leaf\n",
        "sub/__init__.py": "",
        "sub/inner.py": "def f():\n    from .. import far\n    from .sibling import VALUE\n",
        "sub/sibling.py": "VALUE = 1\n",
        "sub/deeper/__init__.py": "",
        "sub/deeper/leaf.py": "from ...far import THING\n",
        "far.py": "THING = 2\n",
        "unused.py": "",
        "sub/unused.py": "",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    monkeypatch.setattr(cache, "PACKAGE", tmp_path)
    found = {path.relative_to(tmp_path).as_posix() for path in cache.sources("stage")}
    assert found == set(files) - {"unused.py", "sub/unused.py"}


class _WithinPipeline(modulefinder.ModuleFinder):
    """Python's own reading of the imports in compiled code, inside functions too, kept to the pipeline."""

    def find_module(self, name, path, parent=None):
        if path is None and name != cache.PACKAGE.name:  # a top-level module other than the pipeline
            raise ImportError(name)
        return super().find_module(name, path, parent)


def test_every_module_a_stage_imports_is_in_its_key():
    for path in sorted(cache.PACKAGE.rglob("*.py")):
        parts = path.relative_to(cache.PACKAGE).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        if not name:
            continue
        finder = _WithinPipeline(path=[str(cache.PACKAGE.parent)])
        finder.import_hook(f"{cache.PACKAGE.name}.{name}")
        imported = {Path(m.__file__) for m in finder.modules.values()} - {cache.PACKAGE / "__init__.py"}
        assert imported - set(cache.sources(name)) == set(), name


def test_an_edit_to_any_check_changes_the_key_of_what_the_verify_code_made(tmp_path, monkeypatch):
    copy = tmp_path / "pipeline"
    shutil.copytree(cache.PACKAGE, copy, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(cache, "PACKAGE", copy)
    key = cache.key(*cache.sources("verify"))
    for path in sorted((copy / "checks").glob("*.py")):
        path.write_text(path.read_text() + "# touched\n")
        assert cache.key(*cache.sources("verify")) != key, path.name
        key = cache.key(*cache.sources("verify"))


def test_key_changes_with_every_kind_of_input(tmp_path):
    path = tmp_path / "a.yaml"
    path.write_text("x: 1")
    base = cache.key(path, np.zeros(3), {"b": [1, 2.0]})
    assert cache.key(path, np.zeros(3), {"b": [1, 2.0]}) == base
    assert cache.key(path, np.zeros(3, np.float32), {"b": [1, 2.0]}) != base
    assert cache.key(path, np.zeros(3), {"b": [1, 2.5]}) != base
    path.write_text("x: 2")
    assert cache.key(path, np.zeros(3), {"b": [1, 2.0]}) != base


def test_results_count_only_when_present_and_made_from_the_same_inputs(tmp_path, monkeypatch):
    stamp, result = tmp_path / "x.key", tmp_path / "x.npz"
    stamp.write_text("k")
    assert not cache.valid(stamp, "k", result)
    result.write_bytes(b"")
    assert cache.valid(stamp, "k", result)
    assert not cache.valid(stamp, "other", result)
    monkeypatch.setattr(cache, "enabled", False)
    assert not cache.valid(stamp, "k", result)


def test_an_npz_of_the_same_arrays_holds_the_same_bytes_whenever_it_is_written(tmp_path):
    from pipeline import geometry

    arrays = {"a|V": np.arange(12.0).reshape(4, 3), "names": np.array(["x", "y"]), "h": 0.002}
    geometry.savez(tmp_path / "one.npz", arrays, compressed=True)
    geometry.savez(tmp_path / "two.npz", dict(arrays), compressed=True)
    assert (tmp_path / "one.npz").read_bytes() == (tmp_path / "two.npz").read_bytes()
    with zipfile.ZipFile(tmp_path / "one.npz") as archive:
        assert {entry.date_time for entry in archive.infolist()} == {(1980, 1, 1, 0, 0, 0)}
    read = np.load(tmp_path / "one.npz")
    assert set(read.files) == set(arrays) and np.array_equal(read["a|V"], arrays["a|V"]) and read["h"] == 0.002


def test_code_key_ignores_comments_and_formatting_and_does_not_poison_recording(tmp_path, monkeypatch):
    pkg = tmp_path / "pipeline"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "uv.lock").write_text('version = 1\nrequires-python = "==3.13.*"\n', encoding="utf-8")
    mod = pkg / "sample.py"
    mod.write_text('"""doc"""\n\ndef add(a, b):\n    return a + b\n', encoding="utf-8")
    monkeypatch.setattr(cache, "PACKAGE", pkg)
    monkeypatch.setattr(cache, "ROOT", tmp_path)
    monkeypatch.setattr(trace, "ROOT", tmp_path)
    monkeypatch.setattr(trace, "PACKAGE", pkg)
    monkeypatch.setattr(trace, "_parsed", {})

    with trace.recording() as used:
        used.told = True  # leave out what this process imported before: another test may have opened a recording first
        k1 = cache.code_key("sample")
    rec = used.record()
    assert "pipeline/sample.py" not in rec["code"]

    # Comments, docstrings and blank lines leave the AST-normalized code key identical
    mod.write_text('"""updated doc"""\n# comment\n\ndef add(a, b):  # inline\n    return a + b\n', encoding="utf-8")
    k2 = cache.code_key("sample")
    assert k2 == k1

    # A real logic change changes the key
    mod.write_text('"""updated doc"""\n\ndef add(a, b):\n    return a - b\n', encoding="utf-8")
    k3 = cache.code_key("sample")
    assert k3 != k1
