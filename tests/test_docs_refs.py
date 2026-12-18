"""The docs' references hold: relative links, section numbers of docs/DESIGN.md, repository paths, the names
`module.NAME` of the pipeline, and the version. Reads tracked files only; needs no build."""

import ast
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / n for n in ("README.md", "CLAUDE.md", "CHANGELOG.md", "NOTICE.md", "viewer/DESIGN.md")]
DOCS += sorted((ROOT / "docs").glob("*.md"))
CODE_DIRS = ("pipeline/", "tests/", "tools/", "viewer/src/", "rig/", "catalog/", "schema/")
CODE_SUFFIXES = {".py", ".ts", ".svelte", ".mjs", ".js", ".swift", ".yaml", ".yml", ".json", ".css", ".md"}
# assets/: the built viewer's
NOT_TRACKED = ("build/", "dist/", "unreleased/", ".cache/", "node_modules/", ".venv/", "assets/")
FOLDERS = {"pipeline", "tests", "tools", "viewer", "rig", "catalog", "schema", "docs", "LICENSES"}
EXTENSIONS = {"py", "json", "yaml", "yml", "md", "ts", "svelte", "mjs", "js", "toml", "glb", "usdz", "swift", "txt"}

DESIGN = (ROOT / "docs/DESIGN.md").read_text(encoding="utf-8")
METADATA = json.loads((ROOT / "schema/metadata.schema.json").read_text(encoding="utf-8"))["properties"]
# Numbered headings ("## 4. Design", "### 4.1 Model") and the decisions (**D1, ...**, | D5 ... |).
SECTIONS = set(re.findall(r"^#{2,3} (\d+(?:\.\d+)?)[. ]", DESIGN, re.M))
SECTIONS |= set(re.findall(r"(?:\*\*|\| )(D\d+)\b", DESIGN))
MENTION = re.compile(r"DESIGN(?:\.md)?`?\s*(?:§\s*)?(D\d+|\d+(?:\.\d+)?)\b")


def prose(path):
    """A document without its fenced code blocks."""
    return re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.S | re.M)


def tracked_code():
    listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    paths = [ROOT / name for name in listed.splitlines() if name.startswith(CODE_DIRS)]
    return [p for p in paths if p.suffix in CODE_SUFFIXES and p.is_file()]


def pipeline_names(module):
    """What pipeline/<module>.py or pipeline/checks/<module>.py defines or imports at top level, or None."""
    for folder in ("pipeline", "pipeline/checks"):
        path = ROOT / folder / f"{module}.py"
        if not path.is_file():
            continue
        names, todo = set(), list(ast.parse(path.read_text(encoding="utf-8")).body)
        while todo:
            node = todo.pop()
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                names.add(node.name)
            elif isinstance(node, ast.Assign | ast.AnnAssign):
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    names |= {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
            elif isinstance(node, ast.Import | ast.ImportFrom):
                names |= {(a.asname or a.name).split(".")[0] for a in node.names}
            else:  # if / try / with at top level
                todo += [s for field in ("body", "orelse", "finalbody") for s in getattr(node, field, [])]
        return names
    return None


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_links_paths_and_names_exist(doc):
    text, here = prose(doc), doc.parent
    history = doc.name == "CHANGELOG.md"  # past entries may name what is gone: its links are checked, its names not
    bad = []
    for target in re.findall(r"\]\(([^)\s]+)", text):
        link = target.split("#")[0]
        if link and not re.match(r"(https?:|mailto:)", link) and not (here / link).exists():
            bad.append(f"link {target}")
    for token in [] if history else re.findall(r"`([^`\n]+)`", text):
        path = re.sub(r":\d+(?:-\d+)?$", "", token)
        if not re.fullmatch(r"[\w./-]+", path) or path.startswith(NOT_TRACKED) or "/" not in path:
            continue
        if re.search(r"\.[A-Za-z]\w*$", path) or path.split("/")[0] in FOLDERS:
            if not any((base / path).exists() for base in (ROOT, here)):
                bad.append(f"path {token}")
    for token in [] if history else re.findall(r"`([a-z_]\w*\.(?:[a-z_][a-z0-9_]*|[A-Z]\w*))(?:\(.*?\))?`", text):
        module, name = token.split(".")
        if name in EXTENSIONS or (module in METADATA and name.islower()):  # a file name, a key of the metadata
            continue
        if (names := pipeline_names(module)) is not None and name not in names:
            bad.append(f"name {token}")
    assert not bad, f"{doc.name} names what is not there: {sorted(set(bad))}"


def test_sections_of_the_design_resolve():
    assert {"1", "4.1", "13.7", "42", "D1", "D5"} <= SECTIONS
    # viewer/DESIGN.md has no numbers of its own, so a number after "DESIGN" is always docs/DESIGN.md's
    assert not re.search(r"^#+ \d", (ROOT / "viewer/DESIGN.md").read_text(encoding="utf-8"), re.M)
    bad = [f"docs/DESIGN.md §{ref}" for ref in re.findall(r"§\s?(\d+(?:\.\d+)?)", DESIGN) if ref not in SECTIONS]
    for path in tracked_code() + DOCS:
        mentions = MENTION.findall(path.read_text(encoding="utf-8"))
        bad += [f"{path.relative_to(ROOT)}: DESIGN {ref}" for ref in mentions if ref not in SECTIONS]
    assert not bad, f"sections that docs/DESIGN.md does not have: {sorted(set(bad))}"


def test_the_version_is_one():
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    pyproject = re.search(r'^version = "(.+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)[1]
    changelog = re.search(r"^## (\d+\.\d+\.\d+)", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)[1]
    assert version == pyproject == changelog
