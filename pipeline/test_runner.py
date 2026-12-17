"""Cross-platform parallel pytest runner with change-aware test selection (`pipeline test`)."""

import ast
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import cache, parallel
from .paths import ROOT

TESTS_DIR = ROOT / "tests"


def _all_test_files():
    return sorted(TESTS_DIR.glob("test_*.py"))


def _git_changed_files():
    """Repository-relative posix paths of modified, staged, or untracked files."""
    changed = set()
    for cmd in (
        ["git", "status", "--porcelain"],
        ["git", "diff", "--name-only", "HEAD"],
    ):
        try:
            out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            continue
        for line in out.splitlines():
            if not line.strip():
                continue
            if cmd[1] == "status":
                entry = line[3:].strip()
                if " -> " in entry:
                    entry = entry.split(" -> ", 1)[1]
                changed.add(entry.replace("\\", "/"))
            else:
                changed.add(line.strip().replace("\\", "/"))
    return sorted(changed)


def _test_imports(path):
    """Pipeline module names (e.g. 'pose', 'checks.holds') directly imported by a test file."""
    mods = set()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return mods
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("pipeline"):
            base = node.module[len("pipeline") :].lstrip(".")
            if base:
                mods.add(base)
                for alias in node.names:
                    candidate = f"{base}.{alias.name}"
                    if cache._file(candidate).exists():
                        mods.add(candidate)
            else:
                for alias in node.names:
                    if cache._file(alias.name).exists():
                        mods.add(alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("pipeline."):
                    mods.add(alias.name[len("pipeline.") :])
    return mods


# Function-local imports that tests depend on without pulling the full pipeline graph into every module
_LAZY_DEPS = {
    "bake": ("balance", "carry", "fixtures", "limits", "rays", "render", "stretch", "verify"),
}
_EXTRA_TESTS = {
    "pipeline/runtime.py": ("test_stages.py",),
}


def _top_level_sources(*modules):
    """Top-level pipeline import closure of `modules` (plus `_LAZY_DEPS`), for targeted `--changed` selection."""
    todo, seen = list(modules), set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        path = cache._file(name)
        if not path.exists():
            continue
        seen.add(name)
        parts = name.split(".")
        todo += [".".join(parts[:i]) for i in range(1, len(parts))]
        todo += _LAZY_DEPS.get(name, ())
        package = parts if path.name == "__init__.py" else parts[:-1]
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        for node in tree.body:  # top-level statements only
            if isinstance(node, ast.ImportFrom) and node.level:
                base = package[: len(package) + 1 - node.level] + (node.module.split(".") if node.module else [])
                todo += [".".join(base[: i + 1]) for i in range(len(base))]
                todo += [m for m in (".".join([*base, alias.name]) for alias in node.names) if cache._file(m).exists()]
    return [cache._file(name) for name in sorted(seen)]


def affected_tests(changed_files=None):
    """Test files affected by `changed_files` (repo-relative posix paths; defaults to git status/diff)."""
    changed = _git_changed_files() if changed_files is None else [f.replace("\\", "/") for f in changed_files]
    if not changed:
        return []
    all_tests = _all_test_files()
    selected = set()
    changed_pipeline_files = set()

    for rel in changed:
        p = ROOT / rel
        if rel.startswith("tests/") and p.name.startswith("test_") and p.suffix == ".py" and p.exists():
            selected.add(p)
        elif rel.startswith("tests/") and p.suffix == ".py":
            # Shared test helpers (e.g. tests/shapes.py) can affect any test
            return all_tests
        elif rel.startswith("pipeline/") and rel.endswith(".py"):
            changed_pipeline_files.add(p.resolve())
            for extra in _EXTRA_TESTS.get(rel, ()):
                if (TESTS_DIR / extra).exists():
                    selected.add(TESTS_DIR / extra)
        elif rel.startswith("rig/"):
            for name in (
                "test_anchors.py",
                "test_balance.py",
                "test_carry.py",
                "test_grip.py",
                "test_limits.py",
                "test_metadata_contract.py",
                "test_motion_files.py",
                "test_pose_skin.py",
                "test_record.py",
                "test_stretch.py",
                "test_verify.py",
                "test_docs_refs.py",
            ):
                if (TESTS_DIR / name).exists():
                    selected.add(TESTS_DIR / name)
        elif rel.startswith("catalog/"):
            for name in ("test_catalog.py", "test_patches.py", "test_metadata_contract.py", "test_docs_refs.py"):
                if (TESTS_DIR / name).exists():
                    selected.add(TESTS_DIR / name)
        elif rel.startswith("schema/"):
            for name in ("test_metadata_contract.py", "test_motion_files.py", "test_docs_refs.py"):
                if (TESTS_DIR / name).exists():
                    selected.add(TESTS_DIR / name)
        elif rel.startswith("docs/") or rel in ("README.md", "CLAUDE.md", "CHANGELOG.md", "NOTICE.md", "VERSION"):
            for name in ("test_docs_refs.py", "test_docs_overview.py"):
                if (TESTS_DIR / name).exists():
                    selected.add(TESTS_DIR / name)
        elif rel.startswith("tools/"):
            for name in ("test_verify.py", "test_export.py", "test_stages.py"):
                if (TESTS_DIR / name).exists():
                    selected.add(TESTS_DIR / name)

    if changed_pipeline_files:
        source_cache = {}

        def _deps_of(mod):
            if mod not in source_cache:
                source_cache[mod] = {f.resolve() for f in _top_level_sources(mod)}
            return source_cache[mod]

        # Direct test_cache & test_docs_refs whenever pipeline files change
        for always in ("test_cache.py", "test_docs_refs.py"):
            if (TESTS_DIR / always).exists():
                selected.add(TESTS_DIR / always)
        for test_file in all_tests:
            if test_file in selected:
                continue
            for mod in _test_imports(test_file):
                if _deps_of(mod) & changed_pipeline_files:
                    selected.add(test_file)
                    break

    return sorted(selected)


def _pack_shards(files, workers):
    """Longest-processing-time (file-size proxy) bin packing into at most `workers` shards."""
    n = max(1, min(workers, len(files)))
    ranked = sorted(files, key=lambda p: p.stat().st_size if p.exists() else 0, reverse=True)
    buckets = [(0, []) for _ in range(n)]
    for path in ranked:
        size = path.stat().st_size if path.exists() else 1
        idx = min(range(n), key=lambda i: buckets[i][0])
        buckets[idx] = (buckets[idx][0] + size, [*buckets[idx][1], path])
    return [shard for _, shard in buckets if shard]


def run(paths=(), changed=False, jobs=None, pytest_args=(), log=print):
    """Run pytest across `paths` (or all tests, or `--changed` tests) in parallel worker processes."""
    if changed:
        files = affected_tests()
        if not files:
            log("no changed files mapped to Python tests (omit --changed to run the full suite)")
            return 0
        log(f"selected {len(files)} affected test file(s): {', '.join(p.name for p in files)}")
    elif paths:
        files = [Path(p) for p in paths]
    else:
        files = _all_test_files()

    workers = jobs if jobs is not None else min(parallel.jobs(), 6)
    # Only shard file-level paths; keep explicit nodeids (file.py::test_x) in one invocation
    file_only = all(p.is_file() and "::" not in str(p) for p in files)
    shards = _pack_shards(files, workers) if file_only and len(files) > 1 and workers > 1 else [files]

    start = time.monotonic()

    def _run_shard(shard):
        cmd = [sys.executable, "-m", "pytest", "-q", *pytest_args, *(str(p) for p in shard)]
        env = {**os.environ, "PIPELINE_JOBS": "1"} if len(shards) > 1 else None
        return shard, subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)

    if len(shards) == 1:
        results = [_run_shard(shards[0])]
    else:
        log(f"running {len(files)} test files across {len(shards)} parallel pytest workers...")
        with ThreadPoolExecutor(max_workers=len(shards)) as pool:
            results = list(pool.map(_run_shard, shards))

    failed = 0
    for idx, (shard, proc) in enumerate(results, start=1):
        summary = (proc.stdout.strip().splitlines() or [""])[-1]
        if proc.returncode != 0:
            failed += 1
            log(f"FAIL worker {idx} ({len(shard)} files): {summary}")
            if proc.stdout:
                log(proc.stdout.rstrip())
            if proc.stderr:
                log(proc.stderr.rstrip())
        else:
            log(f"PASS worker {idx} ({len(shard)} files): {summary}")
    log(f"tests done in {time.monotonic() - start:.1f}s")
    if failed:
        raise SystemExit(1)
    return 0
