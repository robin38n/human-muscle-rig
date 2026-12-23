"""The record of the examples (ADR 36): every value the checks measure, per example pose and clip, on both models.

Every run of the checks (`pipeline all`, `pipeline verify`) writes them to build/verify/values.json; the tracked
tests/data/record.json holds them as recorded. tests/test_record.py fails where a value is worse than recorded by more
than NOISE, and where an example, a model or a measure is on one side only, so that no limit can hide an example getting
worse. `uv run python -m pipeline record` records the values of the last run on purpose; better values pass and may be
recorded.

Values are per example, the worst over the frames a check judges, which the checks give with their results
(checks.keep_worst): shares are fractions, distances metres, angles degrees, volume and stretch ratios. The balance is
the check's, on the lighter model's surface, once per example.
"""

import json

from .checks import LOWER_WORSE, keep_worst
from .paths import BODIES, BODY, ROOT, build_of


def files_of(body):
    """The values of the last run on a body, and their record: each body has its own (ADR 43)."""
    name = "record.json" if body == BODIES[0] else f"record.{body}.json"
    return build_of(body) / "verify" / "values.json", ROOT / "tests" / "data" / name


VALUES, RECORD = files_of(BODY)
# how much a value may come out worse than recorded without counting: the run-to-run noise. Two runs on this machine
# give the same values. Every rest position moved by one float32 step at random, as another machine's arithmetic may
# move it, changed the shares of distorted and flipped triangles by up to 2.5e-5 (a triangle of the lighter model),
# see-through by 1.5e-4 (rays at a face's edge), distances by 1e-6 m and nothing else; these allow about three times
# that, or a few triangles, points or tenths of a millimetre (ADR 36)
NOISE = {
    "distorted": 1e-4, "flipped": 1e-4, "crossing": 1e-4, "see_through": 5e-4, "follow": 1e-4,
    "volume_low": 1e-4, "volume_high": 1e-4, "stretch_low": 1e-4, "stretch_high": 1e-4, "stretch_step": 1e-4,
    "limbs_upper": 1e-4, "limbs_thigh": 1e-4, "limbs_lower": 1e-4, "miss": 1e-4, "gap": 1e-4, "sunk": 1e-4,
    "pressed": 1e-4, "loop": 1e-4, "off": 1e-4, "slide": 1e-4, "roll": 0.05, "inside": 1e-4, "outside": 1e-4,
    "grip": 0.05, "grip_slide": 1e-4,
    "balance": 1e-4, "balance_held": 1e-4, "strap": 1e-4, "band_short": 1e-4, "band_over": 1e-4, "band_body": 1e-4,
    "band_props": 1e-4, "standing_off": 4e-3, "come_through": 5e-3, "cover_skin": 5e-4, "cover_fat": 5e-4,
}  # fmt: skip
DIGITS = 6


def write(found):
    """The values the checks gave with their results ([{example: {variant: {measure: value}}}], checks.keep_worst) as
    one, rounded to DIGITS and written to VALUES; returns them."""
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


def worse(values, recorded, noise=NOISE):
    """What `values` has worse than `recorded` (both {example: {variant: {measure: value}}}) by more than the noise,
    and what is on one side only, as lines."""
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
                if (got[measure] - was[measure]) * sign > noise[measure]:
                    lines.append(f"{example}, {variant}: {measure} {got[measure]:.6g}, recorded {was[measure]:.6g}")
    return lines


def record():
    """`pipeline record`: the values of the last run become the record, when that run checked the repository as it is
    (`all --no-record` and `verify --only` leave the values of an earlier one)."""
    from . import stages  # it imports what imports this module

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
