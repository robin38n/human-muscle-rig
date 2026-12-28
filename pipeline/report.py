"""`pipeline report`: what the last run of the checks says of the model, on every body that was built, in words for
somebody who does not know the pipeline (ADR 4.6): what fails and by how much, what came out worse or better than
before, and the pictures that changed. GitHub shows it for every pull request (.github/workflows/model.yml).

`--keep`, given before a run, puts what the run before it found into build/before/, so that the report compares with
that; without it the values are compared with the record (record.py). What fails there too is named, but only what the
change breaks fails the report.
"""

import base64
import html
import io
import json
import re
import shutil
from dataclasses import dataclass, field
from typing import NamedTuple
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from . import balance, record
from .checks import LOWER_WORSE, body, holds, lengths, raised, surface
from .paths import BODIES, ROOT, build_of, dist_of

OUT = build_of(BODIES[0]) / "report"
BEFORE = build_of(BODIES[0]) / "before"
LINES, NAMES = 30, 4  # lines of a table, and examples named in one
# the test that holds the examples to their record, told in words of its own; behind it the body in brackets
RECORDED = "tests/test_record.py::test_no_example_measures_worse_than_recorded_and_none_is_on_one_side_only"
VISIBLE = 0.05  # share of the room to its limit that a value has to move by for a line of its own
WORDS, LETTERS = 1500, 150  # letters of what a check says itself, and of why a test fails
UNITS = {"%": (100, "{:.3g} %"), "mm": (1000, "{:.1f} mm"), "mm off": (-1000, "{:.1f} mm"), "°": (1, "{:.1f}°"),
         "x": (1, "{:.2f} x"), "cm²": (1e4, "{:.1f} cm²")}  # fmt: skip
# levels of 255 by which a pixel, and share of the pixels by which a picture, has to differ to count as changed
LEVELS, SHARE = 16, 5e-4


class Measure(NamedTuple):
    """A value of the record: what it says of a pose or a clip, its unit (UNITS), the check that judges it and the
    check's limit on the full and on the lighter model, None where it has none of its own."""

    says: str
    unit: str
    check: str
    full: float | None
    lite: float | None


def _measures():
    full, lite = body.LIMITS["pose"], body.LITE_LIMITS["pose"]
    limb, held, foot, band = body.LIMB_LIMITS, holds.HOLD_LIMITS, holds.STANCE_LIMITS, holds.BAND_LIMITS["sunk"]
    grip, (low, high) = holds.GRIP_LIMITS, lengths.STRETCH_BOUNDS

    def of(check, says, unit, limit=None, lighter=None):
        return Measure(says, unit, check, limit, limit if lighter is None else lighter)

    shape, apart, lies = "deformation", "structures stay apart", "broad muscles lie close"
    trunk, hold, bar, stand = "limbs out of the trunk", "anchors and props", "grip on a bar", "stance"
    arms, up = "muscles of raised arms", raised.LIMITS
    return {
        "distorted": of(shape, "surface pulled out of shape", "%", full["distorted"], lite["distorted"]),
        "flipped": of(shape, "surface folded over", "%", full["flipped"], lite["flipped"]),
        "volume_low": of(shape, "the muscle squeezed most, against its volume at rest", "x", full["volume"][0]),
        "volume_high": of(shape, "the muscle swollen most, against its volume at rest", "x", full["volume"][1]),
        "crossing": of(apart, "places where a muscle or bone sinks into the one beside it", "%",
                       body.CONTACT_LIMITS["pose"]),
        "limbs_upper": of(trunk, "an upper arm inside the trunk", "mm", limb["upper"]),
        "limbs_thigh": of(trunk, "a thigh inside the trunk", "mm", limb["thigh"]),
        "limbs_lower": of(trunk, "a forearm or shin inside the trunk", "mm", limb["lower"]),
        "standing_off": of(lies, "a broad muscle standing off what it lies on", "%", body.LYING_LIMIT),
        "come_through": of(lies, "a broad muscle with what it lies on coming through", "%", body.THROUGH_LIMIT),
        "see_through": of("see-through", "holes seen in the surface", "%",
                          surface.SEE_THROUGH["full"], surface.SEE_THROUGH["lite"]),
        "follow": of("lite follows the full", "the lighter model leaving the full one", "%", surface.FOLLOW_SHARE),
        "miss": of(hold, "a held hand, foot or other place off what it is held on", "mm", held["miss"]),
        "gap": of(hold, "the skin at a held place standing off what it rests on", "mm", held["gap"]),
        "pressed": of(hold, "the skin at a held place pressed into what it rests on", "mm", held["pressed"]),
        "sunk": of(hold, "the body inside the equipment or the floor", "mm", held["sunk"]),
        "loop": of(hold, "a repeating clip ending away from where it began", "mm", held["loop"]),
        "strap": of(hold, "the strap of a ring off its length", "mm", held["strap"]),
        "grip": of(bar, "a bar askew in the hand", "°", grip["palm"]),
        "grip_slide": of(bar, "a hand sliding along the bar", "mm", grip["slide"]),
        "off": of(stand, "a flat foot off the floor", "mm", foot["off"]),
        "slide": of(stand, "a standing foot sliding", "mm", foot["slide"]),
        "roll": of(stand, "a flat foot tilted", "°", foot["roll"]),
        "inside": of(stand, "a knee inwards of its foot", "mm", foot["inside"]),
        "outside": of(stand, "a knee outwards of its foot", "mm", foot["outside"]),
        "balance": of("balance", "the centre of mass inside what carries the body", "mm", balance.MARGIN),
        "balance_held": of("balance", "the centre of mass off the bar or ring", "mm off", -balance.HELD),
        "band_short": of("bands", "a band slack", "mm", 0.0),
        "band_over": of("bands", "a band longer than it can be", "mm", 0.0),
        "band_body": of("bands", "a band through the body", "mm", band),
        "band_props": of("bands", "a band through the equipment", "mm", band),
        "stretch_low": of("stretch", "the muscle shortened most, against its length at rest", "x", low),
        "stretch_high": of("stretch", "the muscle stretched most, against its length at rest", "x", high),
        "stretch_step": of("stretch", "the length of a muscle changing between two frames", "x"),
        "raised_open": of(arms, "ribs or the inside of a muscle bare beside the shoulder blade", "cm²", up["open"]),
        "raised_armpit": of(arms, "the blade or the inside of a muscle bare in the armpit", "cm²", up["armpit"]),
        "raised_creased": of(arms, "the shoulder muscle creased", "%", up["creased"]),
    }  # fmt: skip


MEASURES = _measures()
SAYS = {  # what a check holds, by its name without the model it judges
    "glTF validator": "the GLB files keep to the glTF standard",
    "GLB structure": "the GLB holds the parts, colours and clips that the metadata lists",
    "budgets": "the files keep to their sizes and triangle counts",
    "usdchecker --arkit": "the USDZ files keep to Apple's rules",
    "OpenUSD skinning": "OpenUSD moves the surface as the pipeline does",
    "files beside the figure": "the files of the face go with the figure",
    "smooth head": "the head without a face is closed",
    "setup files": "every piece of equipment is at its place in its file",
    "Blender import skinning": "Blender moves the surface as the pipeline does",
    "range of motion": "no pose goes past what a body can take",
    "deformation": "the surface keeps its shape as the joints bend",
    "structures stay apart": "no muscle or bone sinks into the one beside it",
    "broad muscles lie close": "the broad muscles of the trunk lie on what is beneath them",
    "limbs out of the trunk": "arms and legs stay out of the trunk",
    "muscles of raised arms": "back, armpit and shoulder stay closed as the arms go up",
    "limits hold": "every joint reaches the ends of its range, and no pose goes past them",
    "anchors and props": "hands and feet stay where they are held, and the body out of the equipment",
    "grip on a bar": "a hand holds a bar as a fist does",
    "bands": "a band is taut and runs past the body",
    "stance": "standing feet are flat and still, the knees over them",
    "balance": "the body would not fall over",
    "left/right symmetry": "left and right are mirror images",
    "see-through": "the surface shows no holes",
    "cells and patches seen": "every part that takes a colour can be seen",
    "colours read clean": "a highlighted muscle is one clean area of colour",
    "outlines smooth": "the borders between muscles are smooth",
    "lite USDZ without the timeline": "the lighter USDZ without its clips is otherwise the same",
    "closed 2-manifold": "the lighter model is one closed surface",
    "lite follows the full": "the lighter model moves as the full one does",
    "stretch": "muscles lengthen and shorten within what a body does, without jumps",
    "highlights visible": "highlighted muscles show in the pictures",
    "roles visible": "the colours of the muscles in use show in the pictures",
    "three.js skinning": "the browser moves the surface as the pipeline does",
    "RealityKit": "RealityKit loads the model and moves it as the pipeline does",
}
# the checks of the whole model that give no value per example: what they measure is told where it changed
READINGS = ("limits hold", "outlines smooth", "colours read clean", "budgets")
WHO = dict(zip(BODIES, ("man", "woman")))


def moves_of(name):
    """The folder of the moves of motion/ as they are on a body."""
    return ROOT / "motion" / ("" if name == BODIES[0] else name)


def _parts(name):
    """{what was checked: (the folder of its report.json and values.json, its log)} in the build folder of a body."""
    return {
        "the examples": ("verify", "all.log"),
        "the moves of motion/": (f"motion/{moves_of(name).name}", "moves.log"),
    }


def keep(bodies):
    """Put what the last run found on these bodies into BEFORE. It is moved, but for the pictures, which their own check
    keeps: what lies in build/ after the next run is then that run's alone."""
    for name in bodies:
        at, to = build_of(name), BEFORE / name
        shutil.rmtree(to, ignore_errors=True)
        at.mkdir(parents=True, exist_ok=True)  # the next run's log goes there before it makes a file
        for folder, log in _parts(name).values():
            (to / folder).mkdir(parents=True)
            for file in ("report.json", "values.json"):
                if (at / folder / file).exists():
                    (at / folder / file).replace(to / folder / file)
            (at / log).unlink(missing_ok=True)
        if (at / "tests").exists():
            (at / "tests").replace(to / "tests")
        if (at / "renders" / "web").exists():
            shutil.copytree(at / "renders" / "web", to / "web", ignore=shutil.ignore_patterns("*.key"))
        for file in dist_of(name).glob("*.build.json"):
            shutil.copy(file, to / "build.json")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _read(folder):
    """({check: (ok, detail)}, {example: {variant: {measure: value}}}) of a run, each None where it left none."""
    results, values = _json(folder / "report.json"), _json(folder / "values.json")
    return results and {r["name"]: (r["ok"], r["detail"]) for r in results}, values and values["examples"]


def _by_measure(values):
    """{(variant, measure): {example: value}}, of the measures told here."""
    out = {}
    for example, variants in values.items():
        for variant, measures in variants.items():
            for measure, value in measures.items():
                out.setdefault((variant, measure), {})[example] = value
    return out


def _limit(variant, measure):
    return getattr(MEASURES[measure], variant)


def _worse_by(measure, now, was):
    """How much worse `now` is than `was`; negative where it is better."""
    return (was - now) if measure in LOWER_WORSE else (now - was)


def past(values):
    """{(variant, measure): {example: value}} of what lies past the limit of its check."""
    return {
        key: over
        for key, by in _by_measure(values).items()
        if _limit(*key) is not None
        and (over := {e: v for e, v in by.items() if _worse_by(key[1], v, _limit(*key)) > 0})
    }


def shown(measure, value):
    scale, form = UNITS[MEASURES[measure].unit]
    return form.format(value * scale)


def _allowed(variant, measure):
    if (limit := _limit(variant, measure)) is None:
        return ""
    least = measure in LOWER_WORSE and UNITS[MEASURES[measure].unit][0] > 0
    return f"at {'least' if least else 'most'} {shown(measure, limit)}"


class Value(NamedTuple):
    """A value past its limit, or one that moved: of an example (a pose or a clip) on a model of a body, and before the
    change, None where it was not measured then."""

    body: str
    variant: str
    measure: str
    example: str
    now: float
    was: float | None = None


def _over(value):
    """How far past its limit, as a share of the limit."""
    limit = _limit(value.variant, value.measure)
    return _worse_by(value.measure, value.now, limit) / (abs(limit) or 1.0)


def _taken(value):
    """How much of the room there was to its limit the change took, or gave back."""
    limit, noise = _limit(value.variant, value.measure), record.NOISE[value.measure]
    room = 100 * noise if limit is None else max(abs(limit - value.was), noise)
    return abs(value.now - value.was) / room


def _judges(check, variant, measure, checks):
    """Whether a check of a run, by its name there, judges a measure on a model."""
    base = MEASURES[measure].check
    return check == (twin if variant == "lite" and (twin := f"{base}, lite") in checks else base)


def failing(name, checks, values, was_checks, was_values):
    """What fails, and what did before too, by no more than the noise less: the Values past the limits of the checks
    that fail, and for a check that no value explains the row that names it."""
    new, known = [], []
    over, was_over = past(values or {}), past(was_values or {})
    for check in (c for c, (ok, _) in checks.items() if ok is False):
        told = [key for key in over if _judges(check, *key, checks)]
        for variant, measure in told:
            before = was_over.get((variant, measure), {})
            for example, now in over[variant, measure].items():
                was = before.get(example)
                same = was is not None and _worse_by(measure, now, was) <= record.NOISE[measure]
                (known if same else new).append(Value(name, variant, measure, example, now, was))
        if not told:
            before = (was_checks or {}).get(check, (None, ""))[0] is False
            who = WHO[name] + (", lighter model" if ", lite" in check else "")
            words = f"does not hold: {SAYS[check.split(',')[0]]}"
            (known if before else new).append((who, words, f"check “{check}”, below", "", ""))
    return new, known


def moved(name, values, was_values):
    """The Values that are worse than before by more than the noise of the record, and those that are better; those past
    their limit are for `failing`."""
    worse, better = [], []
    before, over = _by_measure(was_values), past(values)
    for (variant, measure), by in _by_measure(values).items():
        was = before.get((variant, measure), {})
        for example, now in by.items():
            if example in was and example not in over.get((variant, measure), ()):
                change = _worse_by(measure, now, was[example])
                if abs(change) > record.NOISE[measure]:
                    (worse if change > 0 else better).append(Value(name, variant, measure, example, now, was[example]))
    return worse, better


def rows_of(found, by, before=False):
    """[(how much, row)] of Values, a row for each measure on a body, that of the example with the most `by` (`_over`,
    `_taken`), which names the others beside it; the most first. `before`: with a column for the value then."""
    out, groups = [], {}
    for value in found:
        groups.setdefault((value.body, value.measure), []).append(value)
    for (name, measure), values in groups.items():
        first, *_ = values = sorted(values, key=by, reverse=True)
        examples = list(dict.fromkeys(value.example for value in values))
        where = ", ".join(examples[:NAMES]) + (f" and {len(examples) - NAMES} more" if len(examples) > NAMES else "")
        who = WHO[name] + (", lighter model" if first.variant == "lite" else "")
        then = (shown(measure, first.was),) if before else ()
        row = (who, MEASURES[measure].says, where, *then, shown(measure, first.now), _allowed(first.variant, measure))
        out.append((by(first), row))
    return sorted(out, key=lambda found: found[0], reverse=True)


def _judged(found):
    """The rows of what `failing` found."""
    return [
        *(row for _, row in rows_of([f for f in found if isinstance(f, Value)], _over)),
        *(f for f in found if not isinstance(f, Value)),
    ]


def tests_of(folder):
    """{test: the first line of why it failed} of the results pytest left in a folder, or None where it left none."""
    files = sorted(folder.glob("*.xml"))
    out = {}
    for file in files:
        for case in ElementTree.parse(file).iter("testcase"):
            for why in (*case.iter("failure"), *case.iter("error")):
                path = case.get("classname", "").replace(".", "/")
                out[f"{path}.py::{case.get('name')}"] = (why.get("message") or "").strip().split("\n")[0]
    return out if files else None


def differs(was, now):
    """(share of the pixels of two pictures that differ, what differs in red on the grey picture)."""
    a, b = (np.asarray(p.convert("RGB"), np.int16) for p in (was, now))
    if a.shape != b.shape:
        return 1.0, now
    apart = np.abs(a - b).max(axis=2) > LEVELS
    grey = np.repeat(np.asarray(now.convert("L"))[..., None] // 2 + 127, 3, axis=2)
    grey[apart] = (214, 48, 38)
    return float(apart.mean()), Image.fromarray(grey.astype(np.uint8))


def _inline(picture):
    held = io.BytesIO()
    picture.convert("RGB").save(held, "JPEG", quality=82)
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(held.getvalue()).decode()}">'


PAGE = """<!doctype html><meta charset="utf-8"><title>Before and after</title><style>
body { font: 15px system-ui; margin: 24px; } figure { margin: 0 0 40px; } img { width: 32%; }
</style><h1>Before and after</h1><p>Each picture before the change, with it, and in red what differs.</p>
"""


def pictures(bodies):
    """([(share of the picture that changed, body, shot)] of the viewer's pictures, most first; how many were compared),
    with those that changed in OUT/pictures.html, before beside after."""
    found, compared = [], 0
    for name in bodies:
        for old in sorted((BEFORE / name / "web").glob("*.png")):
            new = build_of(name) / "renders" / "web" / old.name
            if new.exists():
                compared += 1
                was, now = Image.open(old), Image.open(new)
                share, marked = differs(was, now)
                if share > SHARE:
                    title = f"<figcaption>{html.escape(old.stem)} ({WHO[name]}): {share:.1%} differs</figcaption>"
                    row = " ".join(_inline(p) for p in (was, now, marked))
                    found.append((share, WHO[name], old.stem, f"<figure>{title}{row}</figure>\n"))
    found.sort(key=lambda f: f[0], reverse=True)
    page = OUT / "pictures.html"
    page.unlink(missing_ok=True)
    if found:
        page.write_text(PAGE + "".join(figure for *_, figure in found), encoding="utf-8")
    return [f[:3] for f in found], compared


def _table(head, rows, lines=LINES):
    if not rows:
        return []
    out = [f"| {' | '.join(head)} |", "|---" * len(head) + "|"]
    out += [f"| {' | '.join(cell.replace('|', '/') for cell in row)} |" for row in rows[:lines]]
    return out + ([f"\n… and {len(rows) - lines} more."] if len(rows) > lines else [])


def _folded(title, lines):
    return [f"<details><summary>{title}</summary>\n", *lines, "\n</details>"] if lines else []


def _tail(path, lines=12):
    return path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:] if path.exists() else []


def _alike(was, now):
    """Whether two texts of a check say the same, but for a hundredth of each number."""
    number = r"\d+(?:\.\d+)?(?:e[+-]?\d+)?"
    pairs = zip(re.findall(number, was), re.findall(number, now))
    same = re.sub(number, "", was) == re.sub(number, "", now)
    return same and all(abs(float(a) - float(b)) <= 0.01 * float(a) for a, b in pairs)


def _against(bodies):
    """What the report compares with, in words."""
    commits = {(_json(BEFORE / name / "build.json") or {}).get("commit") for name in bodies}
    known = ", ".join(sorted(commit[:8] for commit in commits if commit))
    return f"the model at {known}" if known else "the record in tests/data/"


@dataclass
class Told:
    """What the checks and the tests of the bodies come to."""

    fails: list = field(default_factory=list)  # what `failing` found
    known: list = field(default_factory=list)  # and what fails without the change too
    worse: list = field(default_factory=list)  # what `moved` found
    better: list = field(default_factory=list)
    stopped: list = field(default_factory=list)  # what did not run to its end
    tests: dict = field(default_factory=dict)  # {test: the first line of why}, once where it fails on both bodies
    known_tests: dict = field(default_factory=dict)
    recorded: list = field(default_factory=list)  # the bodies on which RECORDED fails
    said: list = field(default_factory=list)  # what the failing checks say themselves
    readings: list = field(default_factory=list)  # and those of READINGS, before and now
    again: list = field(default_factory=list)  # the commands that ask them once more

    def checks(self, name, part, folder, log):
        """What the checks of a body found on the examples or on the moves (`_parts`)."""
        examples = folder == "verify"
        flag = "" if name == BODIES[0] else f" --body {name}"
        moves = f"motion {moves_of(name).relative_to(ROOT).as_posix()}{flag}"
        checks, values = _read(build_of(name) / folder)
        was_checks, was_values = _read(BEFORE / name / folder)
        if checks is None:
            lines = _tail(build_of(name) / log)
            self.stopped.append(f"**{WHO[name]}, {part}: the checks did not run to their end.**")
            self.stopped += ["```text", *lines, "```"] if lines else []
            self.again.append(f"all --no-runtime{flag}" if examples else moves)
            return
        if was_values is None and examples and (path := record.files_of(name)[1]).exists():
            was_values = _json(path)["examples"]
        fails, known = failing(name, checks, values, was_checks, was_values)
        worse, better = moved(name, values or {}, was_values or {})
        self.fails, self.known = self.fails + fails, self.known + known
        self.worse, self.better = self.worse + worse, self.better + better
        for check, (ok, detail) in checks.items():
            was = (was_checks or {}).get(check, (ok, detail))[1]
            if ok is False:
                self.said.append(f"- {WHO[name]}, {part}, “{check}”: {detail[:WORDS]}")
                self.again.append(f'verify --only "{check}"{flag}' if examples else moves)
            elif examples and check in READINGS and not _alike(was, detail):
                self.readings.append(f"- {WHO[name]}, “{check}”\n  - before: {was[:WORDS]}\n  - now: {detail[:WORDS]}")

    def tested(self, name):
        """What the tests of a body found."""
        found, was = tests_of(build_of(name) / "tests"), tests_of(BEFORE / name / "tests") or {}
        if found is None:
            self.stopped.append(f"**{WHO[name]}: the tests did not run.**")
        for test, why in (found or {}).items():
            why = why.removeprefix("AssertionError: ").rstrip(":")
            if test.startswith(RECORDED) and test not in was:
                self.recorded.append(test.removeprefix(RECORDED).strip("[]"))
                continue
            (self.known_tests if test in was else self.tests)[test] = why[:LETTERS]

    def breaks(self):
        """What the change breaks, in words, or none."""
        stopped = sum(line.startswith("**") for line in self.stopped)
        return ", ".join(
            many
            for many in (
                _many(len(_judged(self.fails)), "value past what is allowed", "values past what is allowed"),
                "values worse than their record" if self.recorded else "",
                _many(len(self.tests), "failing test", "failing tests"),
                _many(stopped, "run that did not get to its end", "runs that did not get to their end"),
            )
            if many
        )


def _many(count, one, more):
    return f"{count} {one if count == 1 else more}" if count else ""


def _listed(tests):
    lines = [f"- `{test}`: {why}" for test, why in tests.items()]
    return [*lines[:LINES], *([f"- … and {len(lines) - LINES} more"] if len(lines) > LINES else [])]


def _pictured(changed, compared, broken):
    if not compared:
        return []
    most = ", ".join(f"{shot} ({who}) {share:.1%}" for share, who, shot in changed[: 2 * NAMES])
    where = "before beside after in pictures.html, " if broken else ""
    more = f": {where}most in {most}" if changed else ""
    return ["### Pictures", "", f"{len(changed)} of {compared} pictures changed{more}.", ""]


def _commands(again):
    if not again:
        return []
    commands = dict.fromkeys(["all --no-runtime --body both", *again])
    lines = [f"uv run python -m pipeline {command}" for command in commands]
    return ["", "To see it at home, build the model with the change and ask again:", "", "```sh", *lines, "```"]


def _moved(title, values, lines):
    """What measures worse or better than before: a table of what took or gave back a visible share of the room there
    was, and how much more there is."""
    rows = rows_of(values, _taken, before=True)
    plain = [row for share, row in rows if share >= VISIBLE]
    table = _table(("Body", "What", "Where", "Before", "Now", "Allowed"), plain, lines)
    small = len(rows) - len(plain)
    if small:
        rest = f"{small} {'more ' if plain else ''}by less than {VISIBLE:.0%} of the room to the limit."
        table += ["", rest] if table else [rest]
    return [f"### {title} than before", "", *table, ""] if rows else []


def _recorded(bodies):
    """What to do where the examples measure worse than recorded."""
    paths = " and ".join(f"`{record.files_of(name)[1].relative_to(ROOT).as_posix()}`" for name in bodies)
    commands = [f"uv run python -m pipeline record{'' if name == BODIES[0] else f' --body {name}'}" for name in bodies]
    return [
        f"Examples measure worse than recorded in {paths}, or one is new or gone. Either the change gets back to those "
        "values, or, where what it gains is worth it, the new ones are recorded after a build, in a commit that says "
        "why. Without a build at home, say so in the pull request.",
        "",
        "```sh",
        *commands,
        "```",
    ]


def written(told, changed, compared, against):
    """The report as Markdown."""
    broken, judged = told.breaks(), ("Body", "What", "Where", "Measured", "Allowed")
    verdict = f"**Something breaks: {broken}.**" if broken else "**Nothing breaks.**"
    verdict += " Some of it measures worse than before, within what is allowed." if told.worse and not broken else ""
    out = ["## The model with this change", "", f"{verdict} Compared with {against}.", ""]
    for title, lines in (
        ("Did not run through", told.stopped),
        ("Past what is allowed", _table(judged, _judged(told.fails))),
        ("Worse than recorded", _recorded(told.recorded) if told.recorded else []),
    ):
        out += [f"### {title}", "", *lines, ""] if lines else []
    out += [*_moved("Worse", told.worse, 2 * LINES // 3), *_moved("Better", told.better, LINES // 3)]
    if not told.worse and not told.better and not told.stopped:
        out += ["No example and no move measures differently by more than the noise of a build.", ""]
    out += ["### Tests that fail", "", *_listed(told.tests), ""] if told.tests else []
    out += _pictured(changed, compared, broken)
    known = (
        [*_table(judged, _judged(told.known)), "", *_listed(told.known_tests)] if told.known or told.known_tests else []
    )
    out += _folded("Fails without this change too", known)
    out += _folded("What the checks say where they fail", told.said)
    out += _folded("What else reads differently", told.readings)
    files = sorted({test.split("::")[0] for test in told.tests})
    return "\n".join([*out, *_commands([*told.again, *([f"test {' '.join(files)}"] if files else [])])]).rstrip() + "\n"


def run(bodies=BODIES[:1], log=print):
    """Write the report to OUT/summary.md and print it; exits non-zero where the change breaks something."""
    OUT.mkdir(parents=True, exist_ok=True)
    told = Told()
    for name in bodies:
        for part, (folder, its_log) in _parts(name).items():
            told.checks(name, part, folder, its_log)
        told.tested(name)
    text = written(told, *pictures(bodies), _against(bodies))
    (OUT / "summary.md").write_text(text, encoding="utf-8")
    log(text)
    if told.breaks():
        raise SystemExit(1)
