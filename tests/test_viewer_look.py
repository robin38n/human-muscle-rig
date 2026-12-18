"""The viewer's visual rules that reading its source can hold (docs/adr/viewer-visual-rules.md): no transition and no
animation in its styles and components but the ribs of a wait's bar, the stylesheets' colours are the custom properties,
and type has three sizes."""

import re

from pipeline.paths import ROOT

SRC = ROOT / "viewer" / "src"
STYLE = re.compile(r"\b(transition|animation)(-[a-z-]+)?\s*:|@keyframes")  # CSS, and Svelte's transition: directive
SCRIPT = re.compile(r"\.animate\(|svelte/(transition|animate|motion)")
THE_ONE = "ui/LoadBar.svelte"  # it stands still where the system asks for less motion
# shortcut: a colour by its name (white, red) is not seen, add the names when one turns up
COLOUR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?|oklch|oklab|color-mix)\(")
SIZE = re.compile(r"\bfont(?:-size)?\s*:\s*([^;]+);")  # the size comes first of what carries a unit in `font`
LENGTH = re.compile(r"[\d.]+(?:px|r?em|%|pt)")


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


def test_colours_are_the_custom_properties_and_type_has_three_sizes():
    literal, sizes = [], set()
    for path in sorted(SRC.rglob("*")):
        if path.suffix not in {".css", ".svelte"}:
            continue
        name, text = path.relative_to(SRC).as_posix(), path.read_text(encoding="utf-8")
        for line in text.splitlines() if path.suffix == ".css" else []:
            named = name == "styles/base.css" and line.lstrip().startswith("--")  # where a colour gets its name
            if COLOUR.search(line) and not named:
                literal.append(f"{name}: {line.strip()}")
        sizes |= {found[0] for value in SIZE.findall(text) if (found := LENGTH.findall(value))}
    assert not literal, f"colours written outside the custom properties of styles/base.css: {literal}"
    assert sizes <= {"11px", "12px", "13px"}, f"type in sizes other than 13, 12 and 11 px: {sorted(sizes)}"
