import json

from .checks import LOWER_WORSE, keep_worst
from .paths import BODIES, BODY, ROOT, build_of


def files_of(body):
    name = "record.json" if body == BODIES[0] else f"record.{body}.json"
    return build_of(body) / "verify" / "values.json", ROOT / "tests" / "data" / name


VALUES, RECORD = files_of(BODY)
NOISE = {
    "distorted": 1.8e-3, "flipped": 2e-3, "crossing": 2.1e-3, "see_through": 7.5e-4, "follow": 1.5e-3,
    "volume_low": 0.125, "volume_high": 0.09, "stretch_low": 0.12, "stretch_high": 0.065, "stretch_step": 3.4e-3,
    "limbs_upper": 0.014, "limbs_thigh": 0.014, "limbs_lower": 8.5e-3, "miss": 1e-4, "gap": 3.4e-3, "sunk": 1e-3,
    "pressed": 1e-3, "loop": 1e-4, "off": 1e-4, "slide": 1e-4, "roll": 0.05, "inside": 4e-4, "outside": 1e-4,
    "grip": 0.05, "grip_slide": 1e-4, "balance": 5.5e-3, "balance_held": 1e-4, "strap": 1e-4, "band_short": 1e-4,
    "band_over": 1e-4, "band_body": 1e-4, "band_props": 1e-4, "standing_off": 0.015, "come_through": 0.013,
}  # fmt: skip
DIGITS = 6


def write(found):
    merged = {}
    for values in found:
        for example, by in values.items():
            for variant, measures in by.items():
                for measure, value in measures.items():
                    keep_worst(merged, example, variant, measure, value)
    examples = {e: {v: {k: round(x, DIGITS) for k, x in sorted(vals.items())} for v, vals in sorted(by.items())}
                for e, by in sorted(merged.items())}  # fmt: skip
    VALUES.parent.mkdir(parents=True, exist_ok=True)
    VALUES.write_text(json.dumps({"examples": examples}, indent=1, sort_keys=True) + "\n")
    return examples


def worse(values, recorded):
    lines = []
    for example in sorted(set(values) | set(recorded)):
        if example not in values or example not in recorded:
            lines.append(f"{example}: {'not in this run' if example not in values else 'not recorded'}")
            continue
        for variant in sorted(set(values[example]) | set(recorded[example])):
            got, was = values[example].get(variant, {}), recorded[example].get(variant, {})
            for measure in sorted(set(got) | set(was)):
                if measure not in got or measure not in was:
                    side = "not measured in this run" if measure not in got else "not recorded"
                    lines.append(f"{example}, {variant}: {measure} {side}")
                    continue
                sign = -1 if measure in LOWER_WORSE else 1
                if (got[measure] - was[measure]) * sign > NOISE[measure]:
                    lines.append(f"{example}, {variant}: {measure} {got[measure]:.6g}, recorded {was[measure]:.6g}")
    return lines


def record():
    from . import stages

    if not VALUES.exists():
        raise SystemExit(f"no {VALUES.relative_to(ROOT)}: run `uv run python -m pipeline all` first")
    if all(whys := [stages.why("verify", blender) for blender in (False, True)]):
        why = next((w for w in whys if w != "made from other values"), whys[0])
        here = VALUES.relative_to(ROOT)
        raise SystemExit(f"{here} is not of the repository as it is ({why}): run `uv run python -m pipeline all` first")
    values = json.loads(VALUES.read_text())["examples"]
    before = json.loads(RECORD.read_text())["examples"] if RECORD.exists() else {}
    changed = sum(
        values.get(e, {}).get(v, {}).get(k) != before.get(e, {}).get(v, {}).get(k)
        for side in (values, before) for e in side for v in side[e] for k in side[e][v]
    )  # fmt: skip
    RECORD.write_text(json.dumps({"examples": values}, indent=1, sort_keys=True) + "\n")
    print(f"{RECORD.relative_to(ROOT)}: {len(values)} examples recorded, {changed} values changed (both sides counted)")
