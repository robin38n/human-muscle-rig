"""The build record in dist/ (docs/INTEGRATION.md, The build record): commit, changes, time, version and hashes."""

import hashlib
import json
import re
import subprocess
from datetime import UTC, datetime

import pytest

from pipeline import build, kept, stages
from pipeline.paths import BODIES, DIST, ROOT, dist_of

from .shapes import built_whole

NAME = build.NAME
META = DIST / f"{NAME}.json"
built = pytest.mark.skipif(not (DIST / f"{NAME}.build.json").exists(), reason="build the model first")


def git(folder, *args):
    command = ["git", "-C", str(folder), "-c", "user.name=test", "-c", "user.email=test@example.org", *args]
    subprocess.run(command, check=True, capture_output=True)


def test_what_a_build_writes_no_more_goes_with_what_was_kept_of_it(tmp_path, monkeypatch):
    """A setup taken out of the examples left its files' stamps behind, which `pipeline status` called stale from then
    on."""
    monkeypatch.setattr(build, "DIST", tmp_path / "dist")
    monkeypatch.setattr(build, "BUILD", tmp_path / "build")
    monkeypatch.setattr(kept, "build_of", lambda body: tmp_path / "build")
    for name in ("new.glb", "old.glb"):
        kept.file(f"artifacts/{name}", tmp_path / "build" / "artifacts" / name, lambda path: path.write_bytes(b"glb"))
        (tmp_path / "dist" / "library").mkdir(parents=True, exist_ok=True)
        (tmp_path / "dist" / name).write_bytes(b"glb")
    (tmp_path / "dist" / "library" / "old.json").write_text("{}")
    kept.result("attachments", lambda: 1)
    build._forget_others({"new.glb"})
    assert sorted(kept.overview()) == ["artifacts", "attachments"] and kept.overview()["artifacts"][0] == 1
    assert [p.name for p in (tmp_path / "build" / "artifacts").iterdir()] == ["new.glb"]
    assert [p.name for p in (tmp_path / "dist").rglob("*")] == ["new.glb"]


def test_the_state_of_a_checkout_is_its_commit_and_whether_the_tree_has_changes(tmp_path):
    assert build.source_state(tmp_path) == (None, None)  # not a checkout
    git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a")
    git(tmp_path, "add", "a.txt")
    git(tmp_path, "commit", "-q", "-m", "first")
    commit, modified = build.source_state(tmp_path)
    assert re.fullmatch("[0-9a-f]{40}", commit) and modified is False
    (tmp_path / "a.txt").write_text("b")  # a tracked file changed
    assert build.source_state(tmp_path) == (commit, True)
    git(tmp_path, "checkout", "a.txt")
    (tmp_path / "new.txt").write_text("n")  # a file that is not tracked
    assert build.source_state(tmp_path) == (commit, True)
    (tmp_path / ".gitignore").write_text("new.txt\n.gitignore\n")  # ignored files are not changes
    assert build.source_state(tmp_path) == (commit, False)


def test_the_record_names_what_was_built_and_only_its_time_differs_between_two_runs(tmp_path):
    meta = build.info()
    data = {"compatibility": {"skeletonSha256": "ab" * 32}, "layers": [{"id": "skin", "cover": True}]}
    (tmp_path / f"{NAME}.json").write_text("{}\n", newline="\n")
    path = tmp_path / meta["files"]["build"]
    first = build.write_record(path, meta, data, now=datetime(2026, 12, 3, 21, 0, 5, tzinfo=UTC))
    text = path.read_text()
    assert json.loads(text) == first and first["builtAt"] == "2026-12-03T21:00:05Z"
    assert first["metadataSha256"] == hashlib.sha256(b"{}\n").hexdigest() and first["skeletonSha256"] == "ab" * 32
    assert first["name"] == meta["name"] and first["version"] == meta["version"]
    second = build.write_record(path, meta, data, now=datetime(2026, 12, 3, 21, 7, 9, tzinfo=UTC))
    assert {k: v for k, v in first.items() if k != "builtAt"} == {k: v for k, v in second.items() if k != "builtAt"}
    assert text.replace("21:00:05", "21:07:09") == path.read_text() and built_whole(tmp_path)
    without = build.write_record(path, meta, data | {"layers": [{"id": "bones"}]})
    assert without["cover"] is False and not built_whole(tmp_path)


@pytest.mark.skipif(not stages.COVERED, reason="a build without the skin and the fat, tested as such (--no-cover)")
@pytest.mark.parametrize("body", BODIES)
def test_what_a_release_takes_has_the_skin_and_the_fat(body):
    for folder in (dist_of(body), ROOT / dist_of(body).name):  # built for the next release, and the last one
        assert built_whole(folder), f"{folder} was built with --no-cover: `pipeline all` without it builds it whole"


@pytest.mark.skipif(not kept.where("build").exists(), reason="build the model first")
def test_a_build_takes_the_examples_clips_as_they_were_kept():
    """An edit of what writes the files had all of them placed and sampled anew, two fifths of such a build."""
    ran = json.loads(kept.where("build").read_text(encoding="utf-8"))["used"]["code"]["pipeline/build.py"]
    assert "run" in ran and "sample_clips" not in ran


@built
def test_the_shipped_record_is_listed_summed_and_describes_the_shipped_files():
    meta = json.loads(META.read_text())
    assert meta["files"]["build"] == f"{NAME}.build.json"
    record = json.loads((DIST / meta["files"]["build"]).read_text())
    keys = ["name", "version", "commit", "modified", "builtAt", "metadataSha256", "skeletonSha256"]
    assert list(record) == keys + ([] if built_whole(DIST) else ["cover"])
    assert built_whole(DIST) == any(layer.get("cover") for layer in meta["layers"])
    assert record["name"] == meta["name"] and record["version"] == meta["version"]
    assert record["skeletonSha256"] == meta["compatibility"]["skeletonSha256"]
    assert record["metadataSha256"] == hashlib.sha256(META.read_bytes()).hexdigest()
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", record["builtAt"])
    assert record["commit"] is None or re.fullmatch("[0-9a-f]{40}", record["commit"])
    assert isinstance(record["modified"], bool) or record["commit"] is None
    sums = (DIST / f"{NAME}.SHA256SUMS").read_text().splitlines()
    digest = hashlib.sha256((DIST / meta["files"]["build"]).read_bytes()).hexdigest()
    assert f"{digest}  {meta['files']['build']}" in sums
    assert (DIST / meta["files"]["build"]).stat().st_size < 1000
