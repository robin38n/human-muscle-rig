import re
from pathlib import Path

from pipeline import build, sources
from pipeline.paths import ROOT
from tools import comments

LINK = re.compile(r"\]\(([^)\s]+)\)")
FREE = {
    *("public-domain", "CC0-1.0", "Unlicense", "CC-BY-4.0", "MIT", "0BSD", "BSD-2-Clause", "BSD-3-Clause", "ISC"),
    *("Apache-2.0", "OFL-1.1"),
}
CREDIT = re.compile(
    r"^\s*(?:#|//|/\*|<!--) SPDX-(FileCopyrightText|License-Identifier): (.+?)(?: \*/| -->)?$",
    re.M,
)
WRITTEN = {
    *("", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".lock"),
    *(".py", ".c", ".h", ".sh", ".swift", ".ts", ".js", ".mjs", ".svelte", ".css", ".html"),
}
MADE_HERE = ("docs/img/", "docs/progress/", "motion/")


def test_the_release_copy_of_the_notice_links_into_the_repository_and_is_otherwise_the_same():
    text = (ROOT / "NOTICE.md").read_text(encoding="utf-8")
    copy = build.release_notice(text)
    relative = [t for t in LINK.findall(text) if not re.match(r"[a-z]+:", t)]
    assert relative
    assert all(re.match(r"[a-z]+:", t) for t in LINK.findall(copy))
    assert all(f"]({build.REPOSITORY}/{path})" in copy for path in relative)
    assert copy.replace(build.REPOSITORY + "/", "") == text


def test_the_licence_of_the_model_is_where_the_releases_link_to_and_where_github_looks():
    licence = (ROOT / "LICENSES" / "CC-BY-4.0.txt").read_bytes()
    assert (ROOT / "LICENSE-CC-BY").read_bytes() == licence


def test_the_sources_record_names_the_pinned_files_and_their_checksums_and_the_readme_the_files():
    text = (ROOT / "docs" / "sources.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for source in sources.SOURCES.values():
        assert source["file"] in text and source["sha256"] in text
        assert source["file"] in readme


def test_the_credit_is_one_text_wherever_it_is_written():
    for name in ("README.md", "NOTICE.md"):
        quoted = re.findall(r"^> (.+)$", (ROOT / name).read_text(encoding="utf-8"), re.M)
        assert quoted == [build.ATTRIBUTION], f"{name} words the credit differently"
    assert sources.ATTRIBUTION in build.ATTRIBUTION
    assert f'"{sources.ATTRIBUTION}"' in (ROOT / "docs" / "sources.md").read_text(encoding="utf-8")


def test_what_is_taken_over_stands_under_a_licence_that_every_app_can_follow_and_brings_its_text():
    notice = (ROOT / "NOTICE.md").read_text(encoding="utf-8")
    head, *rows = re.findall(r"^\| .+ \| .+ \| (.+) \|$", notice, re.M)
    licences = {re.sub(r"\[(.+)\]\(.+\)", r"\1", row) for row in rows}
    refused = {name for name in licences if name.replace(" ", "-") not in FREE}
    textless = licences - {"CC BY 4.0"} - set(re.findall(r"^## (.+)$", notice, re.M))
    assert head == "Licence" and rows
    assert not refused and not textless, f"CONTRIBUTING.md, Using the work of others: {refused or textless}"


def test_a_picture_a_mesh_or_any_other_file_that_nobody_writes_is_made_here_or_credited():
    notice = (ROOT / "NOTICE.md").read_text(encoding="utf-8")
    names = [path.relative_to(ROOT).as_posix() for path in comments.tracked()]
    whose = [n for n in names if Path(n).suffix not in WRITTEN and not n.startswith(MADE_HERE) and n not in notice]
    assert not whose, f"whose are these? CONTRIBUTING.md, Using the work of others: {whose}"


def lacks_credit(name, text, notice):
    lines = CREDIT.findall(text)
    owners = [said for tag, said in lines if tag == "FileCopyrightText"]
    licences = [said for tag, said in lines if tag == "License-Identifier"]
    named = all(words in notice for words in (name, *owners))
    return bool(lines) and not (named and owners and licences and FREE.issuperset(licences))


def test_code_of_others_names_its_owner_and_a_free_licence_and_stands_in_the_notice():
    notice = (ROOT / "NOTICE.md").read_text(encoding="utf-8")
    files = {p.relative_to(ROOT).as_posix(): p for p in comments.tracked() if p.suffix in {".py", *comments.OPENS}}
    assert not [n for n, p in files.items() if lacks_credit(n, p.read_text(encoding="utf-8", errors="ignore"), notice)]


def test_a_credit_in_code_that_lacks_something_is_found():
    owner, licence = "# SPDX-FileCopyrightText: 2019 Jane Doe\n", "# SPDX-License-Identifier: MIT\n"
    row = "| `a.py`, © 2019 Jane Doe |"
    assert not lacks_credit("a.py", owner + licence, row)
    assert lacks_credit("a.py", owner + licence, "no word of it")
    assert lacks_credit("a.py", owner, row) and lacks_credit("a.py", licence, row)
    assert lacks_credit("a.py", owner + licence.replace("MIT", "GPL-3.0-only"), row)
