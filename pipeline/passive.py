import numpy as np

from . import tables
from .paths import RIG
from .pulls import SIDES, unit


def twist(q, axis):
    axis = unit(np.asarray(axis, float))
    return float(np.degrees(2 * np.arctan2(q[:3] @ axis, q[3]) + np.pi) % 360 - 180)


def sized(moment, share):
    pulls = [{**pull, "torque": float(f"{pull['torque'] * share:.4g}")} for pull in moment["pulls"]]
    return {**moment, **{key: round(moment[key] * share, 4) for key in ("most", "rest")}, "pulls": pulls}


class Tissue:
    def __init__(self, body, path=RIG / "passive.yaml"):
        self.body, table = body, tables.read(path)
        shares = table["share"][body.skeleton.body]
        self.moments = [sized(moment, share) for part, share in shares.items() for moment in table[part]]

    def torques(self, q):
        body, axes = self.body, self.body.skeleton.axes
        out = np.zeros(len(body.turns))
        for moment in self.moments:
            part, what = moment["part"], moment["what"]
            for side in SIDES if (part, "r", what) in body.at else ("",):

                def grows(by, side=side):
                    turned = 0.0
                    for name, per_degree in by.items():
                        joint, rotation = name.split(".")
                        joint = f"{joint}_{side}" if side else joint
                        turned += per_degree * twist(q[body.index[joint]], axes[joint][rotation])
                    return np.exp(turned)

                torque = moment["rest"] + sum(pull["torque"] * grows(pull["by"]) for pull in moment["pulls"])
                out[body.at[part, side, what]] = np.clip(torque, -moment["most"], moment["most"])
        return out
