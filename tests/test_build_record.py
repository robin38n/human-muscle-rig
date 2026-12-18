"""The build record in dist/ (docs/INTEGRATION.md, The build record): commit, changes, time, version and hashes."""

import hashlib
import json
import re
import subprocess
from datetime import UTC, datetime

import pytest

from pipeline import build
from pipeline.paths import DIST

NAME = build.NAME
META = DIST / f"{NAME}.json"
built = pytest.mark.skipif(not (DIST / f"{NAME}.build.json").exists(), reason="build the model first")


def git(folder, *args):
    command = ["git", "-C", str(folder), "-c", "user.name=test", "-c", "user.email=test@example.org", *args]
    subprocess.run(command, check=True, capture_output=True)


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
    data = {"compatibility": {"skeletonSha256": "ab" * 32}}
    (tmp_path / f"{NAME}.json").write_text("{}\n", newline="\n")
    path = tmp_path / meta["files"]["build"]
    first = build.write_record(path, meta, data, now=datetime(2026, 12, 3, 21, 0, 5, tzinfo=UTC))
    text = path.read_text()
    assert json.loads(text) == first and first["builtAt"] == "2026-12-03T21:00:05Z"
    assert first["metadataSha256"] == hashlib.sha256(b"{}\n").hexdigest() and first["skeletonSha256"] == "ab" * 32
    assert first["name"] == meta["name"] and first["version"] == meta["version"]
    second = build.write_record(path, meta, data, now=datetime(2026, 12, 3, 21, 7, 9, tzinfo=UTC))
    assert {k: v for k, v in first.items() if k != "builtAt"} == {k: v for k, v in second.items() if k != "builtAt"}
    assert text.replace("21:00:05", "21:07:09") == path.read_text()


@built
def test_the_shipped_record_is_listed_summed_and_describes_the_shipped_files():
    meta = json.loads(META.read_text())
    assert meta["files"]["build"] == f"{NAME}.build.json"
    record = json.loads((DIST / meta["files"]["build"]).read_text())
    assert list(record) == ["name", "version", "commit", "modified", "builtAt", "metadataSha256", "skeletonSha256"]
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
