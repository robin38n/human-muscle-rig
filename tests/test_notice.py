import re

from pipeline import build, sources
from pipeline.paths import ROOT

LINK = re.compile(r"\]\(([^)\s]+)\)")


def test_the_release_copy_of_the_notice_links_into_the_repository_and_is_otherwise_the_same():
    text = (ROOT / "NOTICE.md").read_text(encoding="utf-8")
    copy = build.release_notice(text)
    relative = [t for t in LINK.findall(text) if not re.match(r"[a-z]+:", t)]
    assert relative  # LICENSE, LICENSES/CC-BY-4.0.txt, docs/sources.md
    assert all((ROOT / path).exists() for path in relative)
    assert all(re.match(r"[a-z]+:", t) for t in LINK.findall(copy))
    assert all(f"]({build.REPOSITORY}/{path})" in copy for path in relative)
    assert copy.replace(build.REPOSITORY + "/", "") == text


def test_the_sources_record_names_the_pinned_files_and_their_checksums_and_the_readme_the_files():
    text = (ROOT / "docs" / "sources.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for source in sources.SOURCES.values():
        assert source["file"] in text and source["sha256"] in text
        assert source["file"] in readme
