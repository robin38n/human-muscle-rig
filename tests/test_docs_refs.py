import ast
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADR = ROOT / "docs/adr"
PROGRESS = ROOT / "docs/progress"
GUIDE = ROOT / "docs/INTEGRATION.md"
PAGES = ROOT / "docs/integration"
DOCS = [ROOT / n for n in ("README.md", "CONTRIBUTING.md", "CLAUDE.md", "CHANGELOG.md", "NOTICE.md")]
DOCS += sorted((ROOT / "docs").glob("*.md")) + sorted(ADR.glob("*.md")) + sorted(PROGRESS.glob("*.md"))
DOCS += sorted(PAGES.glob("*.md"))
DECISIONS = [p for p in sorted(ADR.glob("*.md")) if p.name != "README.md"]
CODE_DIRS = ("pipeline/", "tests/", "tools/", "viewer/src/", "rig/", "catalog/", "schema/")
CODE_SUFFIXES = {".py", ".ts", ".svelte", ".mjs", ".js", ".swift", ".yaml", ".yml", ".json", ".css", ".md"}
NOT_TRACKED = ("build/", "dist/", "unreleased/", ".cache/", "node_modules/", ".venv/", "assets/")
FOLDERS = {"pipeline", "tests", "tools", "viewer", "rig", "catalog", "schema", "docs", "LICENSES"}
EXTENSIONS = {"py", "json", "yaml", "yml", "md", "ts", "svelte", "mjs", "js", "toml", "glb", "usdz", "swift", "txt"}

METADATA = json.loads((ROOT / "schema/metadata.schema.json").read_text(encoding="utf-8"))["properties"]
NUMBER = r"\d+(?:\.\d+)?"
CITED = re.compile(rf"\bADR ({NUMBER}(?:, {NUMBER})*)")
LINKED = re.compile(rf"\[ADR ({NUMBER})[^\]]*\]\(([^)\s#]+)")
AFTER = rf"Superseded by \[ADR {NUMBER}\]\([\w.-]+\.md\)|Withdrawn: .+"
STATUS = re.compile(rf"Accepted \d{{4}}-\d\d-\d\d(?:\. (?:{AFTER}))?\.?")
WORDS, SENTENCE = 200, 25
SECTION = re.compile(r'INTEGRATION(?:\.md)?,? \(?\\?"([^"\\]+)')


def prose(path):
    return re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.S | re.M)


def headings(path):
    return re.findall(r"^#+ (.+)$", prose(path), flags=re.M)


def anchors(path):
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings(path)}


def tracked():
    return subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()


def tracked_code():
    paths = [ROOT / name for name in tracked() if name.startswith(CODE_DIRS)]
    return [p for p in paths if p.suffix in CODE_SUFFIXES and p.is_file()]


def pipeline_names(module):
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
            else:
                todo += [s for field in ("body", "orelse", "finalbody") for s in getattr(node, field, [])]
        return names
    return None


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_links_paths_and_names_exist(doc):
    text, here = prose(doc), doc.parent
    bases = (ROOT, here)
    history = doc.name == "CHANGELOG.md" or doc in DECISIONS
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
        if name in EXTENSIONS or (module in METADATA and name.islower()):
            continue
        if (names := pipeline_names(module)) is not None and name not in names:
            bad.append(f"name {token}")
    assert not bad, f"{doc.name} names what is not there: {sorted(set(bad))}"


def adr_file(number):
    main, _, sub = number.partition(".")
    stem = f"{int(main):02d}" + (f".{sub}" if sub else "")
    return next((p.name for p in DECISIONS if p.name.startswith(stem + "-")), None)


def test_decisions_keep_to_their_form_and_are_in_the_index():
    listed = dict(re.findall(r"^- \[(.+)\]\(([\w.-]+)\)$", (ADR / "README.md").read_text(encoding="utf-8"), re.M))
    bad, numbers = [], [p.name.split("-")[0] for p in DECISIONS]
    assert DECISIONS and len(set(numbers)) == len(numbers), "two decisions have the same number: the later one moves on"
    for path in DECISIONS:
        text = path.read_text(encoding="utf-8")
        lines, number = text.split("\n"), re.match(rf"({NUMBER})-", path.name)
        if not number or not lines[0].startswith(f"# {number[1].lstrip('0')}. "):
            bad.append(f"{path.name}: its number")
        if not STATUS.fullmatch(lines[2]):
            bad.append(f"{path.name}: its status, {lines[2]!r}")
        words = len(text.split()) - len(lines[2].partition(". ")[2].split())
        if words > WORDS:
            bad.append(f"{path.name}: {words} words of {WORDS}")
        prose_of = re.sub(r"\]\([^)]*\)|[*\[]", "", "\n".join(lines[4:]))
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z`])|\n", prose_of):
            if len(sentence.removeprefix("- ").split()) > SENTENCE:
                bad.append(f"{path.name}: more than {SENTENCE} words in a sentence, {sentence!r}")
        if not re.search(r"^\*\*Decision\.\*\*.*^\*\*Consequences\.\*\* ", text, re.S | re.M):
            bad.append(f"{path.name}: its parts, Decision and Consequences")
        if others := [t for t in re.findall(r"\]\(([^)\s]+)", text) if "/" in t and not t.startswith("https:")]:
            bad.append(f"{path.name}: links to what may move, {others}")
        if listed.get(lines[0].removeprefix("# ")) != path.name:
            bad.append(f"{path.name}: not in the index by its title")
    assert not bad, bad


def test_an_accepted_decision_changes_in_its_status_alone():

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, encoding="utf-8").stdout

    base = os.environ.get("BEFORE_PUSH") or git("merge-base", "origin/main", "HEAD").strip()
    if base in ("", git("rev-parse", "HEAD").strip()):
        base = git("rev-parse", "--verify", "--quiet", "HEAD^1").strip()
    if not base:
        pytest.skip("no commit to compare with: a clone without history")
    changed = []
    for name in git("ls-tree", "--name-only", base, "docs/adr/").split():
        before = git("show", f"{base}:{name}").split("\n")
        if len(before) < 3 or not STATUS.fullmatch(before[2]):
            continue
        now = (ROOT / name).read_text(encoding="utf-8").split("\n") if (ROOT / name).exists() else []
        if now[:2] + now[3:] != before[:2] + before[3:]:
            changed.append(name)
    assert not changed, f"write a new decision that supersedes it (docs/adr/README.md): {changed}"


def test_every_page_of_progress_is_in_its_index():
    pages = sorted(p.stem for p in PROGRESS.glob("*.md") if p.name != "README.md")
    index = (PROGRESS / "README.md").read_text(encoding="utf-8")
    assert sorted(re.findall(r"\]\((\d{4}-\d\d-[\w-]+)\.md\)", index)) == pages
    made = {p.stem for p in PROGRESS.iterdir() if p.suffix in (".jpg", ".json")}
    assert made <= set(pages), "a picture without its page"


def test_decisions_cited_as_adr_name_a_file():
    bad, cited = [], 0
    for path in (d for d in DOCS if d.name != "CHANGELOG.md"):
        text = path.read_text(encoding="utf-8")
        for numbers in CITED.findall(text):
            cited += 1
            bad += [f"{path.relative_to(ROOT)}: ADR {n}" for n in numbers.split(", ") if not adr_file(n)]
        for number, target in LINKED.findall(text):
            cited += 1
            if Path(target).name != adr_file(number):
                bad.append(f"{path.relative_to(ROOT)}: [ADR {number}]({target})")
    assert cited and not bad, f"decisions that docs/adr/ does not have: {sorted(set(bad))}"


def test_code_cites_no_decision_as_a_replaced_one_gets_a_new_number():
    citing = [path.relative_to(ROOT).as_posix() for path in tracked_code() if CITED.search(path.read_text("utf-8"))]
    assert not citing, f"say in words what the decision asks for: {citing}"


def test_sections_of_the_guide_named_in_the_schemas_are_there():
    schemas = [path.read_text(encoding="utf-8") for path in (ROOT / "schema").glob("*.json")]
    named = {name for text in schemas for name in SECTION.findall(text)}
    assert named and not named - set(headings(GUIDE))


def test_the_guide_stays_short_and_lists_every_page():
    text = GUIDE.read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 250
    listed = re.findall(r"^\| \[.+?\]\(integration/([\w-]+\.md)\)", text, flags=re.M)
    assert sorted(listed) == sorted(p.name for p in PAGES.glob("*.md"))


def test_the_version_is_one():
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    named = {
        "pyproject.toml": r'^version = "(.+)"',
        "uv.lock": r'^name = "human-muscle-rig"\nversion = "(.+)"',
        "CHANGELOG.md": r"^## (\d+\.\d+\.\d+)",
        "README.md": r"last release, (\d+\.\d+\.\d+)",
        "docs/img/release.svg": r"<title>release: v(.+)</title>",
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
     ("equipment", "A band", "Rings"), ("testing-a-port", "In Swift", "Ports")],
)  # fmt: skip
def test_the_swift_of_the_guide_is_what_the_realitykit_check_compiles(page, heading, source):
    text = (PAGES / f"{page}.md").read_text(encoding="utf-8").split(f"\n## {heading}\n", 1)[1]
    section = text.split("\n## ", 1)[0]

    def code(text):
        return [c for c in (line.split("//")[0].strip() for line in text.splitlines()) if c]

    compiled = iter(code((ROOT / "tools/rkcheck/Sources" / f"{source}.swift").read_text(encoding="utf-8")))
    lines = [line for block in re.findall(r"```swift\n(.*?)```", section, re.S) for line in code(block)]
    assert lines
    for line in lines:
        assert line in compiled, f"not in {source}.swift (or not in this order): {line}"
