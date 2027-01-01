import numpy as np

from . import anchors, examples, fixtures, forms, limits, motionfile, pack, placing, pose

EXAMPLES = (
    "plank",
    "chin_up_hang",
    "wall_sit",
    "half_kneeling_stretch",
    "human_flag",
    "squat_stand",
    "squat_bottom",
    "ring_support",
)
PINS = {"flat_palm": {"pin": True}, "ball": {"pin": True}}
ROOMS = (
    ("squat_stand", "thigh_r", "flexion"),
    ("squat_stand", "shin_l", "rotation"),
    ("squat_bottom", "foot_r", "dorsiflexion"),
    ("chin_up_hang", "scapula_l", "elevation"),
    ("shoulder_low", "upper_arm_r", "abduction"),
    ("shoulder_low", "upper_arm_l", "rotation"),
    ("shoulder_high", "forearm_r", "flexion"),
    ("chains", "spine_04", "rotation"),
    ("past_the_rules", "thigh_l", "flexion"),
    ("past_the_rules", "shin_l", "rotation"),
    ("past_the_rules", "upper_arm_r", "horizontal"),
)
EASED = ("easy_high", "past_the_rules", "legs_too_wide")
DIGITS = 6


def cases(motion):
    sk = motion.skeleton
    ranges = limits.load(sk)
    rhythm = sk.config["drivers"]["shoulder_rhythm"]
    arm = ranges[rhythm["arm"] + "_r"]
    data = examples.examples(motion, poses=EXAMPLES, clips=())

    def easy(end, twins):
        out = {"root": {name: (1 if end else -1) * degrees for name, degrees in zip(sk.axes["root"], (15, 10, 30))}}
        for joint in sk.names:
            angles = {name: r["easy"][end] for name, r in ranges.get(joint, {}).items() if r["easy"][end]}
            side, base = joint[-2:], joint[:-2]
            if not angles or (twins and side == "_l" and ranges.get(base + "_r") == ranges[joint]):
                continue
            out[base if twins and side == "_r" and ranges.get(base + "_l") == ranges[joint] else joint] = angles
        return {"angles": out}

    data["poses"].update(
        {
            "easy_low": easy(0, twins=False),
            "easy_high": easy(1, twins=True),
            "chains": {
                "angles": {
                    "spine": {"flexion": 4},
                    "spine_03": {"flexion": 2},
                    "neck": {"rotation": 10},
                    "fingers_01": {"flexion": 30},
                    "thigh": {"flexion": 20},
                    "thigh_r": {"flexion": 10},
                },
                "chains": {
                    "spine": {"side_bend": [k + 1 for k in range(len(sk.chains["spine"]))]},
                    "fingers_02": {"flexion": [10 * (k + 1) for k in range(len(sk.chains["fingers_02"]))]},
                },
                "lift": 0.1,
            },
            "based": {
                "base": "chains",
                "angles": {"spine": {"rotation": 3}, "thigh": {"abduction": 15}, "forearm": {"flexion": 30}},
            },
            "shoulder_low": {
                "angles": {"upper_arm_r": {"flexion": round(rhythm["from"] * 2 / 3)}, "upper_arm_l": {"abduction": 90}}
            },
            "shoulder_high": {
                "angles": {
                    "upper_arm_r": {"flexion": arm["flexion"]["limit"][1]},
                    "upper_arm_l": {"abduction": arm["abduction"]["limit"][1], "rotation": arm["rotation"]["easy"][0]},
                }
            },
            "shoulder_back": {
                "angles": {
                    "upper_arm_r": {"flexion": arm["flexion"]["limit"][0]},
                    "upper_arm_l": {"abduction": 90, "horizontal": arm["horizontal"]["easy"][0]},
                }
            },
            "point_hang": {
                "base": "chin_up_hang",
                "hold": {"palm_r": {"prop": "bar", "at": -0.1}, "palm_l": {"prop": "bar"}},
            },
            "pinned_plank": {"base": "plank", "hold": {"flat_palm": {"prop": "floor"}, "ball": {"pin": True}}},
            "half_reach": {"base": "squat_bottom", "hold": {"heel": {"prop": "floor"}, "ball": {"pin": True}}},
            "reached": {"base": "squat_bottom", "angles": {"foot_r": {"dorsiflexion": 20}}},
            "plank_bent": {"base": "plank", "angles": {"forearm": {"flexion": 20}}},
            "plank_leg": {
                "base": "plank",
                "hold": {"flat_palm": {"prop": "floor"}, "ball_l": {"prop": "floor"}},
                "angles": {"thigh_r": {"flexion": -15}},
            },
            "bar_reach": {
                "base": "chin_up_hang",
                "angles": {"upper_arm_r": {"flexion": 165, "abduction": -5.3}},
                "reach": ["upper_arm"],
            },
            "pike_straight": {
                "hold": {"flat_palm": {"prop": "floor"}, "ball": {"prop": "floor"}},
                "reach": ["upper_arm"],
                "angles": {
                    "root": {"flexion": 125},
                    "fingers_01": {"flexion": -12},
                    **{
                        joint + side: angles
                        for side in ("_r", "_l")
                        for joint, angles in {
                            "scapula": {"protraction": 5},
                            "upper_arm": {"flexion": 153.4, "abduction": 3.9, "rotation": -33.2},
                            "radius": {"supination": -148},
                            "hand": {"flexion": -67.1, "deviation": 11.3},
                            "thigh": {"flexion": 100, "rotation": -10},
                            "foot": {"dorsiflexion": -20},
                            "toes": {"extension": 50},
                        }.items()
                    },
                },
            },
            "pike_bent": {
                "base": "pike_straight",
                "angles": {"forearm_r": {"flexion": 30}, "forearm_l": {"flexion": 30}},
            },
            "flat_pike": {
                "base": "pike_straight",
                "hold": {"flat_palm": {"prop": "floor"}, "heel": {"prop": "floor"}, "ball": {"prop": "floor"}},
                "reach": ["thigh", "upper_arm"],
                "angles": {"foot_r": {"dorsiflexion": 25}, "foot_l": {"dorsiflexion": 25}},
            },
            "flat_pike_low": {
                "base": "flat_pike",
                "angles": {"forearm_r": {"flexion": 30}, "forearm_l": {"flexion": 30}},
            },
            "hang_behind": {
                "base": "chin_up_hang",
                "angles": {
                    "root": {"flexion": 42.4},
                    **{joint: {"flexion": 0} for chain in ("spine", "neck") for joint in sk.chains[chain]},
                    **{
                        joint + side: angles
                        for side in ("_r", "_l")
                        for joint, angles in {
                            "shoulder": {"elevation": 0},
                            "forearm": {"flexion": 0},
                            "scapula": {"elevation": -5},
                            "upper_arm": {"flexion": arm["flexion"]["limit"][0], "abduction": 4},
                            "radius": {"supination": -170},
                            "hand": {"flexion": 0, "deviation": -15},
                            "thigh": {"flexion": 90},
                            "foot": {"dorsiflexion": -40},
                        }.items()
                    },
                },
            },
            "into_hang_behind": {
                "base": "hang_behind",
                "angles": {
                    "root": {"flexion": 55},
                    **{"upper_arm" + side: {"flexion": -90, "abduction": 8} for side in ("_r", "_l")},
                },
            },
            "past_the_rules": {
                "angles": {
                    "thigh_r": {"flexion": 143, "abduction": -25, "rotation": -50},
                    "shin_r": {"rotation": 40},
                    "foot_r": {"dorsiflexion": 38},
                    "thigh_l": {"flexion": -40, "abduction": 10},
                    "shin_l": {"flexion": 150, "rotation": 30},
                    "scapula_r": {"protraction": 25, "elevation": -10, "upward": 20},
                    "upper_arm_r": {"flexion": 178, "abduction": -10.5},
                    "forearm_r": {"flexion": 138},
                    "scapula_l": {"elevation": 15},
                    "shoulder_l": {"elevation": 20},
                    "upper_arm_l": {"flexion": 150, "abduction": -40},
                    "hand_l": {"flexion": -103},
                    "index_01_l": {"flexion": -50},
                    "hand_r": {"flexion": 80},
                    **{
                        f"{finger}_0{k}_r": {"flexion": degrees}
                        for finger in ("index", "middle", "ring", "little")
                        for k, degrees in ((1, 90), (2, 95), (3, 75))
                    },
                }
            },
            "legs_too_wide": {"angles": {"thigh": {"abduction": 80}, "forearm_r": {"flexion": 160}}},
            "hang_legs_forward": {
                "base": "chin_up_hang",
                "angles": {"thigh" + side: {"flexion": 90} for side in ("_r", "_l")},
                "plumb": True,
            },
            "support_upright": {
                "base": "chin_up_hang",
                "hold": {"palm_heel": {"prop": "bar"}},
                "angles": {
                    joint + side: angles
                    for side in ("_r", "_l")
                    for joint, angles in {
                        "shoulder": {"elevation": 0},
                        "scapula": {"elevation": -10},
                        "upper_arm": {"flexion": 10.1, "abduction": -0.4, "rotation": -61.3, "horizontal": 4.2},
                        "forearm": {"flexion": -2.4},
                        "radius": {"supination": -114.2},
                        "hand": {"flexion": -32.3, "deviation": 8.8},
                        "shin": {"flexion": 25},
                    }.items()
                },
                "plumb": True,
            },
            "banded_hang": {
                "base": "chin_up_hang",
                "setup": "banded_bar",
                "angles": {"root": {"flexion": 8.3}, **{"thigh" + side: {"flexion": 98.3} for side in ("_r", "_l")}},
            },
            "leg_over_the_end": {
                "setup": "long_box",
                "hold": {"body": {"prop": "box"}},
                "angles": {
                    "root": {"flexion": -90},
                    "thigh_l": {"flexion": 105},
                    "shin_l": {"flexion": 125},
                    "thigh_r": {"flexion": -12},
                    "shin_r": {"flexion": 95},
                },
            },
        }
    )
    box = {"id": "box", "kind": "box", "size": [0.6, 0.7, 1.8], "at": [0.0, 0.35, -1.66]}
    data["setups"]["long_box"] = {"props": [box]}
    props = data["setups"]["pullup_bar"]["props"]
    height = next(p["at"][1] for p in props if p["id"] == "bar")
    band = {"id": "band", "kind": "band", "at": [-0.08, round(height - 0.01, 6), 0.01], "anchor": "instep_r"}
    data["setups"]["banded_bar"] = {"props": [*props, {**band, "length": 1.0, "longest": 2.5, "radius": 0.006}]}
    data["clips"] = {
        "pass_and_hop": {
            "keys": [
                {"time": 0.0, "pose": "shoulder_low"},
                {"time": 0.2, "pose": "shoulder_high", "pass": True},
                {"time": 0.4, "pose": "shoulder_back"},
                {"time": 0.6, "pose": "based", "hop": 0.1},
            ]
        },
        "pinned": {
            "keys": [
                {"time": 0.0, "pose": "plank", "hold": PINS},
                {"time": 0.3, "pose": "plank_bent", "hold": PINS},
                {"time": 0.5, "pose": "plank_bent", "hold": {"flat_palm": {"prop": "floor"}, "ball": {"pin": True}}},
            ]
        },
        "pinned_on_the_floor_rule": {
            "keys": [
                {"time": 0.0, "pose": "shoulder_low", "hold": {"ball": {"pin": True}}},
                {"time": 0.2, "pose": "shoulder_high"},
            ]
        },
        "let_go": {
            "keys": [
                {"time": 0.0, "pose": "plank", "hold": PINS, "letGo": ["ball_r"]},
                {"time": 0.3, "pose": "plank_leg"},
                {"time": 0.6, "pose": "plank"},
            ]
        },
        "let_go_reaching": {
            "keys": [
                {"time": 0.0, "pose": "pike_bent"},
                {"time": 0.2, "pose": "pike_bent", "letGo": ["flat_palm_r"]},
                {
                    "time": 0.4,
                    "pose": "pike_bent",
                    "hold": {"flat_palm_l": {"prop": "floor"}, "ball": {"prop": "floor"}},
                    "reach": ["upper_arm_l"],
                },
                {"time": 0.6, "pose": "pike_straight"},
            ]
        },
        "flight": {
            "keys": [
                {"time": 0.0, "pose": "squat_stand", "letGo": ["heel", "ball"]},
                {"time": 0.3, "pose": "squat_bottom"},
            ]
        },
        "legs_reach": {
            "keys": [
                {"time": 0.0, "pose": "squat_stand"},
                {"time": 0.5, "pose": "squat_bottom"},
                {"time": 0.6, "pose": "squat_bottom", "reach": []},
            ]
        },
        "arms_reach": {"keys": [{"time": 0.0, "pose": "pike_straight"}, {"time": 0.3, "pose": "pike_bent"}]},
        "reach_ends": {
            "keys": [
                {"time": 0.0, "pose": "pike_straight"},
                {"time": 0.2, "pose": "pike_bent"},
                {"time": 0.4, "pose": "pike_bent", "reach": []},
                {"time": 0.6, "pose": "pike_straight", "reach": []},
            ]
        },
        "bar_reach": {
            "setup": "pullup_bar",
            "keys": [
                {"time": 0.0, "pose": "chin_up_hang", "reach": ["upper_arm"]},
                {"time": 0.3, "pose": "bar_reach"},
            ],
        },
        "settle": {"keys": [{"time": 0.0, "pose": "flat_pike"}, {"time": 0.3, "pose": "flat_pike_low"}]},
        "held_on_a_bar": {
            "setup": "pullup_bar",
            "keys": [
                {"time": 0.0, "pose": "into_hang_behind", "reach": ["upper_arm"]},
                {"time": 0.2, "pose": "hang_behind"},
                {"time": 0.4, "pose": "hang_behind"},
            ],
        },
        "plumb_on_a_bar": {
            "setup": "pullup_bar",
            "keys": [
                {"time": 0.0, "pose": "chin_up_hang", "reach": ["upper_arm"], "plumb": True},
                {"time": 0.1, "pose": "hang_legs_forward", "pass": True},
                {"time": 0.2, "pose": "hang_legs_forward"},
                {"time": 0.3, "pose": "hang_legs_forward", "plumb": False},
            ],
        },
        "rings_move": {
            "setup": "rings",
            "keys": [
                {"time": 0.0, "pose": "ring_support", "reach": ["upper_arm"]},
                {
                    "time": 0.1,
                    "pose": "ring_support",
                    "hold": {
                        "palm_r": {"prop": "ring_r", "swing": [-0.02, 0.03], "tilt": 25},
                        "palm_l": {"prop": "ring_l", "swing": [0.02, 0.03], "tilt": 25},
                    },
                },
            ],
        },
    }
    motionfile.check(data, "ports")
    return data


def _round(values):
    return (np.round(np.asarray(values, float), DIGITS) + 0.0).tolist()


def _tidy(value):
    value = round(float(value), DIGITS) + 0.0
    return int(value) if value.is_integer() else value


def _rotations(skeleton, q):
    return {skeleton.names[j]: _round(q[j]) for j in range(len(q)) if abs(q[j][3]) < 1 - 1e-9}


def _frames(skeleton, q):
    return {name: _round(q[:, j]) for j, name in enumerate(skeleton.names) if (np.abs(q[:, j, 3]) < 1 - 1e-9).any()}


def _motion(skeleton, data):
    return pose.Motion(skeleton, [motionfile.short_form(data)], anchors=anchors.load(skeleton))


def _rings(skeleton, motion, setup, hold, q, root):
    rings = motion.setups.get(setup, {})
    world = pose.world_matrices(skeleton, q, root)
    bands = {
        name: {"from": _round(band.start), "to": _round(band.end), "radius": _tidy(band.radius)}
        for name, band in anchors.bands(rings, motion.anchors, world).items()
    }
    if not any(prop.kind == "ring" for prop in rings.values()):
        return {"bands": bands} if bands else {}
    out = {}
    held = anchors.pose_frame(hold, motion.anchors).targets
    for name, drawn in anchors.rings(rings, held, pose.world_matrices(skeleton, q, root)).items():
        (_, at, turn, _), (_, _, strap, stretch) = drawn.parts()
        out[name] = {
            "ring": {"translation": _round(at), "rotation": _round(pose.mat_quat(turn))},
            "strap": {"rotation": _round(pose.mat_quat(strap)), "stretch": _tidy(stretch)},
        }
    return {"rings": out, **({"bands": bands} if bands else {})}


def _limits(motion):
    together = limits.Together(motion.skeleton)
    angles = {name: motion.angles(spec, f"pose {name}") for name, spec in motion.poses.items()}
    outside = {
        name: {
            level: [{"rule": b.rule, "of": list(b.of), "by": _tidy(b.by)} for b in found]
            for level in limits.LEVELS
            if (level == "limit" or name in EASED) and (found := together.outside(a, level))
        }
        for name, a in angles.items()
    }
    room = [
        {
            "pose": name,
            "joint": joint,
            "rotation": rotation,
            **{level: _round(together.room(joint, rotation, angles[name], level)) for level in limits.LEVELS},
        }
        for name, joint, rotation in ROOMS
        if name in angles
    ]
    return {"poses": outside, "room": room}


def _floor(m, drawn):
    step, count, runs = placing.FLOOR_STEP, 0, {}
    face = [i.cell for i in pack.of_face(m.instances)] if drawn else []
    for name, layer in (drawn or m).layers.items():
        parent = pack.layer_of(name) or name
        source = m.layers[parent]
        if drawn is None or source.limb is None:
            count += len(range(0, len(layer.V), step))
            continue
        limb = "" if name == parent else name.removesuffix(f"_{parent}")
        indices = np.flatnonzero((source.limb == forms.limbs().index(limb)) & ~np.isin(source.cell, face))
        count += int(np.count_nonzero(indices % step == 0))
        starts = np.flatnonzero(np.diff(indices, prepend=-1) != 1)
        if len(starts):
            runs[name] = np.column_stack((starts, indices[starts])).tolist()
    return count, runs


def reference(m, data, drawn=None):
    sk = m.skeleton
    motion = _motion(sk, data)
    resting, poses, clips = set(), {}, {}
    for name, spec in motion.poses.items():
        q, _ = motion.local(name)
        placed, root = placing.place_pose(m, motion, name)
        setup, hold = anchors.pose_hold(motion, name)
        resting |= anchors.resting(hold or {}, motion.anchors)
        angles = motion.angles(spec, f"pose {name}")
        poses[name] = {
            "angles": {
                joint: {
                    rotation: _tidy(angles[joint][rotation]) for rotation in sk.axes[joint] if rotation in angles[joint]
                }
                for joint in sk.names
                if joint in angles
            },
            "solved": _rotations(sk, q),
            "turn": _round(fixtures._turns(placed[None], q[None])[0]),
            "rotations": _rotations(sk, placed),
            "rootTranslation": _round(root),
            **({"setup": setup} if setup else {}),
            **({"hold": hold} if hold else {}),
            **_rings(sk, motion, setup, hold, placed, root),
        }
    for name in motion.clips:
        times, q, lift = motion.sample(name)
        setup, holds = anchors.clip_holds(motion, name)
        reach = [
            {"time": r["time"], "reach": [sk.names[j] for j in r["reach"]]} for r in anchors.clip_reach(motion, name)
        ]
        plumb = anchors.clip_plumb(motion, name)
        placed, root = placing.place_clip(m, motion, name, q, lift)
        resting = resting.union(*(anchors.resting(entry["hold"], motion.anchors) for entry in holds))
        clips[name] = {
            "fps": pose.FPS,
            "frames": len(times),
            "lift": _round(lift),
            "sampled": _frames(sk, q),
            **({"setup": setup} if setup else {}),
            **({"holds": holds} if holds else {}),
            **({"reach": reach} if reach else {}),
            **({"plumb": plumb} if plumb else {}),
            "turns": _round(fixtures._turns(placed, q)),
            "rotations": _frames(sk, placed),
            "rootTranslation": _round(root),
        }
    layers = (drawn or m).layers
    surface = {name: fixtures._surface(sk, layers, motion.anchors[name]) for name in sorted(resting)}
    count, runs = _floor(m, drawn)
    points = {fixtures.FLOOR: count}
    points.update({name: len(s["weights"]) // 4 for name, s in surface.items()})
    surfaces = {"vertices": {name: len(layer.V) for name, layer in layers.items()}, "floorStep": placing.FLOOR_STEP}
    if runs:
        surfaces["floorRuns"] = runs
    return {
        "motion": data,
        "surfaces": {**surfaces, "points": points},
        "poses": poses,
        "clips": clips,
        "limits": _limits(motion),
    }


def write(path, m, motion, drawn=None):
    path.write_text(examples.dumps(reference(m, cases(motion), drawn)), encoding="utf-8", newline="\n")
