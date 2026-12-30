import json
import platform
import subprocess

from . import cost, kept, trace
from .checks import LOWER_WORSE, keep_worst
from .paths import BODIES, BODY, ROOT, build_of


def files_of(body):
    name = "record.json" if body == BODIES[0] else f"record.{body}.json"
    return build_of(body) / "verify" / "values.json", ROOT / "tests" / "data" / name


VALUES, RECORD = files_of(BODY)
NOISE = {
    "distorted": 1.8e-3, "flipped": 2e-3, "crossing": 2.1e-3, "see_through": 7.5e-4,
    "volume_low": 0.125, "volume_high": 0.09, "stretch_low": 0.12, "stretch_high": 0.065, "stretch_step": 3.4e-3,
    "limbs_upper": 0.014, "limbs_thigh": 0.014, "limbs_lower": 8.5e-3, "miss": 1e-4, "gap": 3.4e-3, "sunk": 1e-3,
    "pressed": 1e-3, "loop": 1e-4, "off": 1e-4, "slide": 1e-4, "roll": 0.05, "inside": 4e-4, "outside": 1e-4,
    "grip": 0.05, "grip_slide": 1e-4, "balance": 5.5e-3, "balance_held": 1e-4, "strap": 1e-4, "band_short": 1e-4,
    "band_over": 1e-4, "band_body": 1e-4, "band_props": 1e-4, "standing_off": 0.015, "come_through": 0.013,
}  # fmt: skip
DIGITS = 6
DATA = ("catalog", "motion", "rig", "schema")
OF_ONE_KIND = ("artifacts", "renders", "runtime")
OF_NO_WHOLE_RUN = ("carry-groups", "closeups", "space")
MEASURED = ("instructions", "units")
WORTH_A_ROW, LOADED_BY_THE_FIRST = 1e10, 6e9
DEARER, UNSTEADY = 0.15, 0.05


def write(found):
    merged = {}
    for values in found:
        for example, measures in values.items():
            for measure, value in measures.items():
                keep_worst(merged, example, measure, value)
    examples = {e: {k: round(x, DIGITS) for k, x in sorted(by.items())} for e, by in sorted(merged.items())}
    VALUES.parent.mkdir(parents=True, exist_ok=True)
    VALUES.write_text(json.dumps({"examples": examples}, indent=1, sort_keys=True) + "\n")
    return examples


def worse(values, recorded):
    lines = []
    for example in sorted(set(values) | set(recorded)):
        if example not in values or example not in recorded:
            lines.append(f"{example}: {'not in this run' if example not in values else 'not recorded'}")
            continue
        got, was = values[example], recorded[example]
        for measure in sorted(set(got) | set(was)):
            if measure not in got or measure not in was:
                side = "not measured in this run" if measure not in got else "not recorded"
                lines.append(f"{example}: {measure} {side}")
                continue
            sign = -1 if measure in LOWER_WORSE else 1
            if (got[measure] - was[measure]) * sign > NOISE[measure]:
                lines.append(f"{example}: {measure} {got[measure]:.6g}, recorded {was[measure]:.6g}")
    return lines


def tools():
    compiler = subprocess.run(["cc", "--version"], capture_output=True, text=True, check=False).stdout
    return {
        "compiler": compiler.partition("\n")[0],
        "counts_instructions": cost.counted(),
        "packages": trace.lock(),
        "system": platform.platform(),
    }


def costs(body=BODY):
    found = {}
    for name, why, held in kept.each_of(body):
        store, _, part = name.partition("/")
        if not why and store not in OF_NO_WHOLE_RUN:
            row = found.setdefault(store if part and store in OF_ONE_KIND else name, dict.fromkeys(MEASURED, 0))
            for measure, spent in zip(MEASURED, held.get("spent") or (0, 0)):
                row[measure] += spent
            reads = {file for file in held["used"]["files"] if file.split("/")[0] in DATA}
            row["reads"] = sorted(reads.union(row.get("reads", ())))
    return found


def _each(row):
    return row["instructions"] / max(row["units"], 1)


def _beyond(row, was, share):
    expected = _each(was) * max(row["units"], 1)
    return (row["instructions"] - expected) / (share * expected + LOADED_BY_THE_FIRST)


def _a_part(now, was):
    return now["units"] < was["units"] / 2


def dearer(now, recorded, same_tools):
    lines = []
    for name, row in now.items():
        if (was := recorded.get(name)) is None:
            if row["instructions"] >= WORTH_A_ROW + LOADED_BY_THE_FIRST:
                lines.append(f"{name}: {row['instructions'] / 1e9:.0f} billion instructions, not recorded")
            continue
        if same_tools and not row["instructions"]:
            lines.append(f"{name}: stands without what it cost")
        if more := sorted(set(row["reads"]) - set(was["reads"])):
            lines.append(f"{name}: a change of {', '.join(more)} makes it anew now")
        if row["units"] > (1 + DEARER) * was["units"]:
            lines.append(f"{name}: {row['units'] / max(was['units'], 1):.2f} times the work recorded")
        if same_tools and not _a_part(row, was) and _beyond(row, was, DEARER) > 1:
            lines.append(f"{name}: {_each(row) / _each(was):.2f} times the instructions for the same work")
    return lines


def _settled(now, recorded, same_tools):
    rows = {}
    for name, row in now.items():
        was = recorded.get(name)
        if was and (_a_part(row, was) or not row["instructions"]):
            row = {**was, "reads": row["reads"]}
        elif was and same_tools and abs(_beyond(row, was, UNSTEADY)) < 1 and row["units"] == was["units"]:
            row = {**was, "reads": row["reads"]}
        if was or row["instructions"] >= WORTH_A_ROW:
            rows[name] = {**row, "instructions": float(f"{row['instructions']:.3g}")}
    return rows


def record(only=None):
    from . import stages

    if not VALUES.exists():
        raise SystemExit(f"no {VALUES.relative_to(ROOT)}: run `uv run python -m pipeline all` first")
    if all(whys := [stages.why("verify", blender) for blender in (False, True)]):
        why = next((w for w in whys if w != "made from other values"), whys[0])
        here = VALUES.relative_to(ROOT)
        raise SystemExit(f"{here} is not of the repository as it is ({why}): run `uv run python -m pipeline all` first")
    held = {"examples": {}, "cost": {}, "tools": None} | (json.loads(RECORD.read_text()) if RECORD.exists() else {})
    if only != "cost":
        values, before = json.loads(VALUES.read_text())["examples"], held["examples"]
        both = [(e, k) for side in (values, before) for e in side for k in side[e]]
        changed = sum(values.get(e, {}).get(k) != before.get(e, {}).get(k) for e, k in both)
        held["examples"] = values
        print(f"{len(values)} examples recorded, {changed} values changed (both sides counted)")
    now, used = costs(), tools()
    same = used == held["tools"]
    for line in dearer(now, held["cost"], same):
        print(line)
    held["cost"] = _settled(now, held["cost"], same)
    if any(row["instructions"] for row in now.values()):
        held["tools"] = used
    RECORD.write_text(json.dumps(held, indent=1, sort_keys=True) + "\n")
    print(f"{RECORD.relative_to(ROOT)}: the cost of {len(held['cost'])} stages, sheets and checks recorded")
