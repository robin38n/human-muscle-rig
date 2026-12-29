import re

from pipeline.paths import ROOT

SRC = ROOT / "viewer" / "src"
STYLE = re.compile(r"\b(transition|animation)(-[a-z-]+)?\s*:|@keyframes")
SCRIPT = re.compile(r"\.animate\(|svelte/(transition|animate|motion)")
THE_ONE = {"styles/figure.css": 2}
STILL = re.compile(r"@media \(prefers-reduced-motion: no-preference\) \{\s*\.load-ribs \{\s*animation:")
COLOUR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?|oklch|oklab|color-mix)\(")
SIZE = re.compile(r"\bfont(?:-size)?\s*:\s*([^;]+);")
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
    assert found == THE_ONE, f"the interface moves in {found}"
    assert STILL.search((SRC / "styles/figure.css").read_text(encoding="utf-8")), "the ribs move for less motion too"


def test_colours_and_sizes_of_type_are_the_custom_properties():
    literal, sizes = [], []
    for path in sorted(SRC.rglob("*")):
        if path.suffix not in {".css", ".svelte"}:
            continue
        name, text = path.relative_to(SRC).as_posix(), path.read_text(encoding="utf-8")
        for line in text.splitlines() if path.suffix == ".css" else []:
            named = name == "styles/base.css" and line.lstrip().startswith("--")
            if COLOUR.search(line) and not named:
                literal.append(f"{name}: {line.strip()}")
        sizes += [f"{name}: {value}" for value in SIZE.findall(text) if LENGTH.search(value)]
    assert not literal, f"colours written outside the custom properties of styles/base.css: {literal}"
    assert not sizes, f"sizes of type written outside --text, --text-2 and --text-3: {sizes}"
