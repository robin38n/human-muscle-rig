import json

import numpy as np

from pipeline import anchors, bake, check_run, pose
from pipeline.paths import RIG, ROOT

DATA = ROOT / "tests" / "data"


def quiet(*_):
    pass


def motion_of(m, *paths):
    return pose.Motion(m.skeleton, [RIG / "motion", *paths], body=pose.Body(m), anchors=anchors.load(m.skeleton))


def judged(path, out, rays=True):
    solved, m, light = bake.solve(path, out, quiet)
    if not rays:
        checks = [name for name in bake.CHECKED if not name.startswith("see-through")]
        results, _ = check_run.run(
            check_run.Placed(m, light, solved.motion, solved.placed, solved.clips), checks, quiet
        )
        return solved, {r["name"]: r for r in results}
    try:
        results = bake.check(solved, m, light, out, log=quiet)
    except SystemExit:
        results = json.loads((out / "report.json").read_text())
    return solved, {r["name"]: r for r in results}


def failed(results):
    return [name for name, r in results.items() if not r["ok"]]


def held(solved):
    return check_run.held(solved.motion, solved.placed, solved.clips)


def clip_of(solved, name):
    (clip,) = (c for c in solved.clips if c["name"] == name)
    return clip["rotations"], clip["root_translation"]


def turned_by(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def degrees_between(a, b):
    relative = pose.qmul(a, pose.qconj(b))
    return np.degrees(2 * np.arctan2(np.linalg.norm(relative[..., :3], axis=-1), np.abs(relative[..., 3])))
