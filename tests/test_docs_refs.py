"""The docs' references hold: relative links, the decisions cited as "ADR N" and the index of docs/adr/, repository
paths, the names `module.NAME` of the pipeline, and the version. Reads tracked files only; needs no build."""

import ast
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADR = ROOT / "docs/adr"
PROGRESS = ROOT / "docs/progress"
GUIDE = ROOT / "docs/INTEGRATION.md"
PAGES = ROOT / "docs/integration"
DOCS = [ROOT / n for n in ("README.md", "CLAUDE.md", "CHANGELOG.md", "NOTICE.md")]
DOCS += sorted((ROOT / "docs").glob("*.md")) + sorted(ADR.glob("*.md")) + sorted(PROGRESS.glob("*.md"))
DOCS += sorted(PAGES.glob("*.md"))
CODE_DIRS = ("pipeline/", "tests/", "tools/", "viewer/src/", "rig/", "catalog/", "schema/")
CODE_SUFFIXES = {".py", ".ts", ".svelte", ".mjs", ".js", ".swift", ".yaml", ".yml", ".json", ".css", ".md"}
TEXT = CODE_SUFFIXES | {".txt", ".toml"}
# assets/: the built viewer's
NOT_TRACKED = ("build/", "dist/", "unreleased/", ".cache/", "node_modules/", ".venv/", "assets/")
FOLDERS = {"pipeline", "tests", "tools", "viewer", "rig", "catalog", "schema", "docs", "LICENSES"}
EXTENSIONS = {"py", "json", "yaml", "yml", "md", "ts", "svelte", "mjs", "js", "toml", "glb", "usdz", "swift", "txt"}

METADATA = json.loads((ROOT / "schema/metadata.schema.json").read_text(encoding="utf-8"))["properties"]
NUMBER = r"\d+(?:\.\d+)?"
# "ADR 36", "ADR 20, 28" and "ADR 2, D5" in code and comments; [ADR 36](36-limits-by-what-shows.md) in documents
CITED = re.compile(rf"\bADR ({NUMBER}(?:, {NUMBER})*)(?:, (D\d))?")
LINKED = re.compile(rf"\[ADR ({NUMBER})[^\]]*\]\(([^)\s#]+)")
# the files the design record was kept in before docs/adr/, and the section marks that cited them
OLD_FORM = re.compile(r"(?:docs|viewer)/DESIGN\.md|\bDESIGN\s*§|§\s?\d")
# a section of the guide named in code: INTEGRATION.md, "Equipment"; INTEGRATION.md ("Testing a port")
SECTION = re.compile(r'INTEGRATION(?:\.md)?,? \(?\\?"([^"\\]+)')


def prose(path):
    """A document without its fenced code blocks."""
    return re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.S | re.M)


def headings(path):
    return re.findall(r"^#+ (.+)$", prose(path), flags=re.M)


def anchors(path):
    """What GitHub calls the headings of a document in a link."""
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings(path)}


def tracked():
    return subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()


def tracked_code():
    paths = [ROOT / name for name in tracked() if name.startswith(CODE_DIRS)]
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
    viewer = doc.name.startswith("viewer-")  # the paths of the viewer's files are relative to viewer/
    bases = (ROOT, here, ROOT / "viewer") if viewer else (ROOT, here)
    history = doc.name == "CHANGELOG.md"  # past entries may name what is gone: its links are checked, its names not
    bad = []
    for target in re.findall(r"\]\(([^)\s]+)", text):
        link = target.split("#")[0]
        if link and not re.match(r"(https?:|mailto:)", link) and not (here / link).exists():
            bad.append(f"link {target}")
        page = here / link if link else doc
        if "#" in target and page.suffix == ".md" and page.is_file() and not re.match(r"https?:", target):
            if target.split("#")[1] not in anchors(page):
                bad.append(f"section {target}")
    for token in [] if history else re.findall(r"`([^`\n]+)`", text):
        path = re.sub(r":\d+(?:-\d+)?$", "", token)
        if not re.fullmatch(r"[\w./-]+", path) or path.startswith(NOT_TRACKED) or "/" not in path:
            continue
        if re.search(r"\.[A-Za-z]\w*$", path) or path.split("/")[0] in FOLDERS:
            if not any((base / path).exists() for base in bases):
                bad.append(f"path {token}")
    for token in [] if history else re.findall(r"`([a-z_]\w*\.(?:[a-z_][a-z0-9_]*|[A-Z]\w*))(?:\(.*?\))?`", text):
        module, name = token.split(".")
        if name in EXTENSIONS or (module in METADATA and name.islower()):  # a file name, a key of the metadata
            continue
        if (names := pipeline_names(module)) is not None and name not in names:
            bad.append(f"name {token}")
    assert not bad, f"{doc.name} names what is not there: {sorted(set(bad))}"


def adr_file(number):
    """The name of the file a decision is in; a section made of subsections (4, 13) is its first subsection's file."""
    main, _, sub = number.partition(".")
    stem = f"{int(main):02d}" + (f".{sub}" if sub else "")
    names = sorted(p.name for p in ADR.glob("*.md") if p.name[:2].isdigit())
    found = [n for n in names if n.startswith(stem + "-")] or [n for n in names if not sub and n.startswith(stem + ".")]
    return found[0] if found else None


def test_adr_files_carry_their_number_and_the_index_lists_them():
    files = sorted(p for p in ADR.glob("*.md") if p.name != "README.md")
    assert files
    for path in files:
        heading = path.read_text(encoding="utf-8").split("\n", 1)[0]
        number = re.match(r"(\d\d)(?:\.(\d+))?-", path.name)
        if number:
            assert heading.startswith(f"# {int(number[1])}" + (f".{number[2]}" if number[2] else "") + ". "), path.name
        else:
            assert path.name.startswith("viewer-") and re.fullmatch(r"# [A-Z].+", heading), path.name
    index = (ADR / "README.md").read_text(encoding="utf-8")
    linked = [t for t in re.findall(r"\]\(([^)\s]+)\)", index) if not re.match(r"(https?:|mailto:)", t)]
    assert not [t for t in linked if not (ADR / t.split("#")[0]).exists()]
    assert {p.name for p in files} <= {Path(t.split("#")[0]).name for t in linked if "/" not in t}


def test_every_visible_change_has_a_page_and_the_index_lists_it():
    pages = sorted(p.stem for p in PROGRESS.glob("*.md") if p.name != "README.md")
    index = (PROGRESS / "README.md").read_text(encoding="utf-8")
    assert sorted(re.findall(r"\]\((\d{4}-\d\d-[\w-]+)\.md\)", index)) == pages
    made = {p.stem for p in PROGRESS.iterdir() if p.suffix in (".jpg", ".json")}
    assert made <= set(pages), "a picture without its page"


def test_decisions_cited_as_adr_name_a_file():
    bad, cited = [], 0
    decisions = (ADR / "02-founding-decisions-d1-to-d5.md").read_text(encoding="utf-8")
    for path in tracked_code() + [d for d in DOCS if d.name != "CHANGELOG.md"]:
        text = path.read_text(encoding="utf-8")
        for numbers, label in CITED.findall(text):
            cited += 1
            bad += [f"{path.relative_to(ROOT)}: ADR {n}" for n in numbers.split(", ") if not adr_file(n)]
            if label and not re.search(rf"(?:\*\*|\| ){label}\b", decisions):  # D1 in bold, D2 to D5 in the table
                bad.append(f"{path.relative_to(ROOT)}: {label}")
        for number, target in LINKED.findall(text):
            cited += 1
            if Path(target).name != adr_file(number):
                bad.append(f"{path.relative_to(ROOT)}: [ADR {number}]({target})")
    assert cited and not bad, f"decisions that docs/adr/ does not have: {sorted(set(bad))}"


def test_sections_of_the_guide_named_in_code_are_there():
    named = {}
    for path in tracked_code():
        text = re.sub(r"\s*\n\s*(?:#|//|\*)?\s*", " ", path.read_text(encoding="utf-8"))
        for name in SECTION.findall(text):
            named.setdefault(name, path.relative_to(ROOT).as_posix())
    assert named and not {name: path for name, path in named.items() if name not in headings(GUIDE)}


def test_the_guide_stays_short_and_lists_every_page():
    text = GUIDE.read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 250
    listed = re.findall(r"^\| \[.+?\]\(integration/([\w-]+\.md)\)", text, flags=re.M)
    assert sorted(listed) == sorted(p.name for p in PAGES.glob("*.md"))


def test_no_reference_to_the_old_design_files_is_left():
    assert not (ROOT / "docs/DESIGN.md").exists() and not (ROOT / "viewer/DESIGN.md").exists()
    listed = tracked()
    bad = []
    for name in listed:
        path = ROOT / name
        if path.suffix in TEXT and name != "CHANGELOG.md" and path != Path(__file__) and path.is_file():
            if OLD_FORM.search(path.read_text(encoding="utf-8")):
                bad.append(name)
    assert not bad, f"these still cite the old design files or a section mark; run the references script: {bad}"


def test_the_version_is_one():
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    named = {  # where the last release is named
        "pyproject.toml": r'^version = "(.+)"',
        "uv.lock": r'^name = "human-muscle-rig"\nversion = "(.+)"',
        "CHANGELOG.md": r"^## (\d+\.\d+\.\d+)",
        "README.md": r"last release, (\d+\.\d+\.\d+)",
        "docs/progress/README.md": r"^## (\d+\.\d+\.\d+)",
        "docs/integration/versions.md": r'^ "version": "(.+)"',
        ".github/ISSUE_TEMPLATE/bug_report.yml": r"placeholder: (\d+\.\d+\.\d+)",
    }
    for path, pattern in named.items():
        found = re.search(pattern, (ROOT / path).read_text(encoding="utf-8"), re.M)
        assert found and found[1] == version, path


@pytest.mark.parametrize(
    "page, heading, source",
    [("motion-files", "In Swift", "Motion"), ("animation", "Compact clip files", "Compact"),
     ("prop-looks", "Finish: what it is made of", "Rings"), ("equipment", "Rings", "Rings"),
     ("equipment", "A band", "Rings"), ("testing-a-port", "In Swift", "Ports"), ("skin-and-face", "Morphs", "Cover")],
)  # fmt: skip
def test_the_swift_of_the_guide_is_what_the_realitykit_check_compiles(page, heading, source):
    """Every line of Swift under a heading of a page of the guide, in its order, is in the file of tools/rkcheck that
    the RealityKit check builds and runs (comments aside)."""
    text = (PAGES / f"{page}.md").read_text(encoding="utf-8").split(f"\n## {heading}\n", 1)[1]
    section = text.split("\n## ", 1)[0]

    def code(text):
        return [c for c in (line.split("//")[0].strip() for line in text.splitlines()) if c]

    compiled = iter(code((ROOT / "tools/rkcheck/Sources" / f"{source}.swift").read_text(encoding="utf-8")))
    lines = [line for block in re.findall(r"```swift\n(.*?)```", section, re.S) for line in code(block)]
    assert lines
    for line in lines:
        assert line in compiled, f"not in {source}.swift (or not in this order): {line}"
