"""The viewer's interface does not move (viewer/DESIGN.md, Rules): no transition and no animation in its styles and
components, with one exception, the ribs of a wait's bar."""

import re

from pipeline.paths import ROOT

SRC = ROOT / "viewer" / "src"
STYLE = re.compile(r"\b(transition|animation)(-[a-z-]+)?\s*:|@keyframes")  # CSS, and Svelte's transition: directive
SCRIPT = re.compile(r"\.animate\(|svelte/(transition|animate|motion)")
THE_ONE = "ui/LoadBar.svelte"  # it stands still where the system asks for less motion


def test_nothing_of_the_interface_moves_but_the_ribs_of_a_waits_bar():
    found = {}
    for path in sorted(SRC.rglob("*")):
        if path.suffix not in {".css", ".svelte", ".ts"} or ".test." in path.name:
            continue
        text = path.read_text(encoding="utf-8")
        hits = SCRIPT.findall(text) + (STYLE.findall(text) if path.suffix != ".ts" else [])
        if hits:
            found[path.relative_to(SRC).as_posix()] = len(hits)
    assert list(found) == [THE_ONE], f"the interface moves in {found}"
    assert "prefers-reduced-motion" in (SRC / THE_ONE).read_text(encoding="utf-8")
