"""A motion file as `pipeline motion` solves and judges it, for the tests that look at what was placed and baked."""

import json

import numpy as np

from pipeline import anchors, bake, check_run, pose
from pipeline.paths import RIG, ROOT

DATA = ROOT / "tests" / "data"


def quiet(*_):
    pass


def motion_of(m, *paths):
    """The examples and what the motion files `paths` add to them, on the model `m`."""
    return pose.Motion(m.skeleton, [RIG / "motion", *paths], body=pose.Body(m), anchors=anchors.load(m.skeleton))


def judged(path, out, rays=True):
    """What was solved of a motion file (bake.Solved) and {check: its result}, also where a check fails. Without `rays`
    the see-through is left out, more than half of the time: for a file that is wrong in its holds, whose twin that is
    right has it."""
    solved, m, light = bake.solve(path, out, quiet)
    if not rays:
        checks = [name for name in bake.CHECKED if not name.startswith("see-through")]
        results, _ = check_run.run(
            check_run.Placed(m, light, solved.motion, solved.placed, solved.clips), checks, quiet
        )
        return solved, {r["name"]: r for r in results}
    try:
        results = bake.check(solved, m, light, out, log=quiet)
    except SystemExit:  # after writing them
        results = json.loads((out / "report.json").read_text())
    return solved, {r["name"]: r for r in results}


def failed(results):
    return [name for name, r in results.items() if not r["ok"]]


def held(solved):
    """The poses and clips of `solved` in the form the checks of holds and balance take."""
    return check_run.held(solved.motion, solved.placed, solved.clips)


def clip_of(solved, name):
    """The local rotations and root translations of a clip as baked."""
    (clip,) = (c for c in solved.clips if c["name"] == name)
    return clip["rotations"], clip["root_translation"]


def turned_by(a, b):
    """Degrees between two rotation matrices."""
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def degrees_between(a, b):
    """Degrees between quaternions, including turns too small to resolve from the cosine alone."""
    relative = pose.qmul(a, pose.qconj(b))
    return np.degrees(2 * np.arctan2(np.linalg.norm(relative[..., :3], axis=-1), np.abs(relative[..., 3])))
