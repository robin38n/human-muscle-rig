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


def test_the_licence_of_the_model_is_where_the_releases_link_to_and_where_github_looks():
    licence = (ROOT / "LICENSES" / "CC-BY-4.0.txt").read_bytes()  # the notice of every release links here
    assert (ROOT / "LICENSE-CC-BY").read_bytes() == licence  # GitHub shows the licences it finds in the root


def test_the_sources_record_names_the_pinned_files_and_their_checksums_and_the_readme_the_files():
    text = (ROOT / "docs" / "sources.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for source in sources.SOURCES.values():
        assert source["file"] in text and source["sha256"] in text
        assert source["file"] in readme


def test_the_credit_is_one_text_wherever_it_is_written():
    # the files of the release take it from build.ATTRIBUTION; README and NOTICE are written by hand
    for name in ("README.md", "NOTICE.md"):
        quoted = re.findall(r"^> (.+)$", (ROOT / name).read_text(encoding="utf-8"), re.M)
        assert quoted == [build.ATTRIBUTION], f"{name} words the credit differently"
    # the publisher's own wording, whole: in the credit, and as docs/sources.md quotes the licence page
    assert sources.ATTRIBUTION in build.ATTRIBUTION
    assert f'"{sources.ATTRIBUTION}"' in (ROOT / "docs" / "sources.md").read_text(encoding="utf-8")
