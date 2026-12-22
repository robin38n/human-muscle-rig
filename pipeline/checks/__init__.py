"""The checks `verify.run` runs, a module per area. Each check returns (ok, detail); one that measures the examples puts
the worst value of each of its measures over an example's frames into `values` where it is given (`keep_worst`): the
record of the examples collects them (record.py, ADR 36)."""

import math

LOWER_WORSE = {"volume_low", "stretch_low", "balance", "balance_held"}  # the others are worse when higher
# what lies this near to a worst value found in a block of frames is measured again by itself (pose.Surface.skinned):
# the sums of a block round otherwise, and of two frames that mirror each other the last bit names one
TIE = 1e-9


def keep_worst(values, example, variant, measure, value):
    """Keep in `values` ({example: {variant: {measure: value}}}; None keeps nothing) the worse of what it holds and
    `value`, of the example ("pose <name>", "clip <name>") on the model `variant` ("full", "lite"). A value that is
    None or not finite counts for nothing."""
    if values is None or value is None or not math.isfinite(value):
        return
    entry = values.setdefault(example, {}).setdefault(variant, {})
    if measure not in entry or (value < entry[measure] if measure in LOWER_WORSE else value > entry[measure]):
        entry[measure] = float(value)
