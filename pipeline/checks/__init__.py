import math

LOWER_WORSE = {"volume_low", "stretch_low", "balance", "balance_held"}
TIE = 1e-9


def keep_worst(values, example, measure, value):
    if values is None or value is None or not math.isfinite(value):
        return
    entry = values.setdefault(example, {})
    if measure not in entry or (value < entry[measure] if measure in LOWER_WORSE else value > entry[measure]):
        entry[measure] = float(value)
