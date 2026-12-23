"""Reference data for ports of the pose rules (dist/human-muscle-rig.ports.json, ADR 18).

A motion file in the public form whose poses and clips use every rule of posing at least once, and what the pipeline
makes of it step by step: the angles each pose spells out (twins, chains, `base`), the local rotations of the solve,
the turn and root translation of the placement, the rotations with the legs that reach, and for a clip the frames
sampled from its keys before and after placement; and what the poses lie outside of (`limits`, ADR 22). A port of
`Rig.solve`, `Holds`, `Motion.sample` and `Together` meets these values without the pipeline, step by step, so that a
difference names the rule it lies in. The surface points that the floor rule and the holds on a plane rest with are a
rule on the GLB's vertices (`surfaces`), not a list.
"""

import numpy as np

from . import anchors, examples, fixtures, limits, pose

# examples that show a rule as they are
EXAMPLES = (
    "plank",  # palms and balls on the floor: the root turned on hands and feet
    "chin_up_hang",  # hands on a line, the bar
    "wall_sit",  # a region (`back`) on the face of a box, heels by `within` on the floor
    "half_kneeling_stretch",  # the knee by `within` and the region `toes` on the floor
    "human_flag",  # hands on an upright line, the pole
    "squat_stand",  # legs that reach
    "squat_bottom",
    "pike",  # arms that reach
    "ring_support",  # hands on rings, swung and leaning: where the rings and their straps are drawn
)
PINS = {"flat_palm": {"pin": True}, "ball": {"pin": True}}
# rotations of a pose whose room `limits` gives: bounded by ranges, by rules, by shapes and by what is outside already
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
    ("past_the_rules", "upper_arm_r", "horizontal"),
)
EASED = ("easy_high", "past_the_rules", "legs_too_wide")  # poses of which `limits` says it at the easy ends as well
FLOOR_STEP = 3  # the floor rule takes every third vertex of each layer (pose.floor_offset)
DIGITS = 6  # decimals of angles, rotations and translations, as in the metadata


def cases(motion):
    """The motion file of the reference data, in the public form: the poses of EXAMPLES as the release has them, and
    poses and clips made up for the rules those leave out, with angles taken from the limits and the shoulder rhythm
    where a rule turns on them."""
    sk = motion.skeleton
    ranges = limits.load(sk)
    rhythm = sk.config["drivers"]["shoulder_rhythm"]
    arm = ranges[rhythm["arm"] + "_r"]
    data = examples.examples(motion, poses=EXAMPLES, clips=())

    def easy(end, twins):
        """Every rotation at one end of its `easy` range (the root, which has none, turned), paired joints as twins."""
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
            # each joint of a chain once by one angle, once by a list; a joint and twins given twice add up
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
            # a name replaces all the base gives it (spine, thigh), others stay (spine_03, thigh_r), so does `lift`
            "based": {
                "base": "chains",
                "angles": {"spine": {"rotation": 3}, "thigh": {"abduction": 15}, "forearm": {"flexion": 30}},
            },
            # the shoulder rhythm and the collarbone: an arm below the rhythm's start, raised, at its limits, behind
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
            # shown by itself a pose ignores its pins, and bends no leg whose heel or ball only a pin holds
            "pinned_plank": {"base": "plank", "hold": {"flat_palm": {"prop": "floor"}, "ball": {"pin": True}}},
            "half_reach": {"base": "squat_bottom", "hold": {"heel": {"prop": "floor"}, "ball": {"pin": True}}},
            # a leg that reaches and has to bend: the right foot turned off the floor (its name replaces the base's)
            "reached": {"base": "squat_bottom", "angles": {"foot_r": {"dorsiflexion": 20}}},
            "plank_bent": {"base": "plank", "angles": {"forearm": {"flexion": 20}}},
            # the right foot lifted behind, held on the palms and the left ball alone
            "plank_leg": {
                "base": "plank",
                "hold": {"flat_palm": {"prop": "floor"}, "ball_l": {"prop": "floor"}},
                "angles": {"thigh_r": {"flexion": -15}},
            },
            # an arm that reaches and has to bend: the right hand lower than the left on the bar
            "bar_reach": {
                "base": "chin_up_hang",
                "angles": {"upper_arm_r": {"flexion": 165, "abduction": -5.3}},
                "reach": ["upper_arm"],
            },
            "pike_bent": {"base": "pike", "angles": {"forearm_r": {"flexion": 30}, "forearm_l": {"flexion": 30}}},
            # flat feet whose straight legs reach, and arms that reach: the root and the limbs solved together
            "flat_pike": {
                "base": "pike",
                "hold": {"flat_palm": {"prop": "floor"}, "heel": {"prop": "floor"}, "ball": {"prop": "floor"}},
                "reach": ["thigh", "upper_arm"],
                "angles": {"foot_r": {"dorsiflexion": 25}, "foot_l": {"dorsiflexion": 25}},
            },
            "flat_pike_low": {
                "base": "flat_pike",
                "angles": {"forearm_r": {"flexion": 30}, "forearm_l": {"flexion": 30}},
            },
            # the arms at the end of their range behind the body, hanging from a bar, and on the way into it; 4 degrees
            # out, alone they miss the bar by 7 mm, far from the 0.1 mm at which root and arms are solved together. The
            # trunk is straight there and the shoulders are not drawn up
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
                    **{"upper_arm" + side: {"flexion": -115, "abduction": 8} for side in ("_r", "_l")},
                },
            },
            # poses no body takes: what the rotations leave each other and what the shapes keep apart (`limits`)
            "past_the_rules": {
                "angles": {
                    "thigh_r": {"flexion": 150, "abduction": -25, "rotation": -50},
                    "shin_r": {"rotation": 40},
                    "foot_r": {"dorsiflexion": 38},
                    "thigh_l": {"flexion": -40, "abduction": 10},
                    "shin_l": {"flexion": 140},
                    "scapula_r": {"protraction": 25, "elevation": -10, "upward": 20},
                    "upper_arm_r": {"flexion": 178, "abduction": -10.5},
                    "forearm_r": {"flexion": 145},
                    "scapula_l": {"elevation": 15},
                    "shoulder_l": {"elevation": 20},
                    "upper_arm_l": {"flexion": 150, "abduction": -40},
                    "hand_l": {"flexion": -115},
                    "index_01_l": {"flexion": -30},
                }
            },
            "legs_too_wide": {"angles": {"thigh": {"abduction": 80}, "forearm_r": {"flexion": 160}}},
            # placed by gravity: hanging with the legs raised in front, held on the bar's line (free to slide along it
            # as well), and propped on straight arms on top of the bar, authored upright: each turned about the bar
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
            # a band from the bar to an instep, the legs held out level: where it is drawn
            "banded_hang": {
                "base": "chin_up_hang",
                "setup": "banded_bar",
                "angles": {"root": {"flexion": 8.3}, **{"thigh" + side: {"flexion": 98.3} for side in ("_r", "_l")}},
            },
        }
    )
    props = data["setups"]["pullup_bar"]["props"]
    height = next(p["at"][1] for p in props if p["id"] == "bar")  # each body's bar has its own
    band = {"id": "band", "kind": "band", "at": [-0.08, round(height - 0.01, 6), 0.01], "anchor": "instep_r"}
    data["setups"]["banded_bar"] = {"props": [*props, {**band, "length": 1.0, "longest": 2.5, "radius": 0.006}]}
    data["clips"] = {
        # eased between keys that stop, a key passed, `lift` between keys and a hop
        "pass_and_hop": {
            "keys": [
                {"time": 0.0, "pose": "shoulder_low"},
                {"time": 0.2, "pose": "shoulder_high", "pass": True},
                {"time": 0.4, "pose": "shoulder_back"},
                {"time": 0.6, "pose": "based", "hop": 0.1},
            ]
        },
        # pinned from the first frame, where the plank's own hold sets the figure down: the bent elbows turn it about
        # its root; then the palms held on the floor, the balls keeping their pins
        "pinned": {
            "keys": [
                {"time": 0.0, "pose": "plank", "hold": PINS},
                {"time": 0.3, "pose": "plank_bent", "hold": PINS},
                {"time": 0.5, "pose": "plank_bent", "hold": {"flat_palm": {"prop": "floor"}, "ball": {"pin": True}}},
            ]
        },
        # pinned from the first frame where the floor rule sets it down: its pose has no hold of its own
        "pinned_on_the_floor_rule": {
            "keys": [
                {"time": 0.0, "pose": "shoulder_low", "hold": {"ball": {"pin": True}}},
                {"time": 0.2, "pose": "shoulder_high"},
            ]
        },
        # the right ball let go after the first key and lifted; at the last the plank's hold takes it on the floor and
        # keeps the pins of the others
        "let_go": {
            "keys": [
                {"time": 0.0, "pose": "plank", "hold": PINS, "letGo": ["ball_r"]},
                {"time": 0.3, "pose": "plank_leg"},
                {"time": 0.6, "pose": "plank"},
            ]
        },
        # the bent right arm, which reaches, let go: it keeps its bend in that frame and eases it out by the next key,
        # and the root the shift the palm gave it; the last key takes the palm again, the arm bent onto the floor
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
                {"time": 0.6, "pose": "pike"},
            ]
        },
        # all let go: the figure flies from the first frame and lands in the squat, whose hold takes the feet again,
        # its centre of mass above where it left
        "flight": {
            "keys": [
                {"time": 0.0, "pose": "squat_stand", "letGo": ["heel", "ball"]},
                {"time": 0.3, "pose": "squat_bottom"},
            ]
        },
        # legs that reach, until a key's own `reach` ends it
        "legs_reach": {
            "keys": [
                {"time": 0.0, "pose": "squat_stand"},
                {"time": 0.5, "pose": "squat_bottom"},
                {"time": 0.6, "pose": "squat_bottom", "reach": []},
            ]
        },
        # arms that reach: palms pinned where they come down on the floor, with their whole turn
        "arms_reach": {"keys": [{"time": 0.0, "pose": "pike"}, {"time": 0.3, "pose": "pike_bent"}]},
        # the arms bent by their reach until a key ends it: they keep their bend in its frame and let it go by the next
        "reach_ends": {
            "keys": [
                {"time": 0.0, "pose": "pike"},
                {"time": 0.2, "pose": "pike_bent"},
                {"time": 0.4, "pose": "pike_bent", "reach": []},
                {"time": 0.6, "pose": "pike", "reach": []},
            ]
        },
        # a hand that reaches a bar: pinned where it comes down along it, free to roll about it
        "bar_reach": {
            "setup": "pullup_bar",
            "keys": [
                {"time": 0.0, "pose": "chin_up_hang", "reach": ["upper_arm"]},
                {"time": 0.3, "pose": "bar_reach"},
            ],
        },
        # straight legs pinned: the root and the limbs solved together
        "settle": {"keys": [{"time": 0.0, "pose": "flat_pike"}, {"time": 0.3, "pose": "flat_pike_low"}]},
        # arms that reach the end of their range, the hands pinned on a bar they roll about: the root and the arms
        # solved together, the root turned about the bar's line; still where the keys stop
        "held_on_a_bar": {
            "setup": "pullup_bar",
            "keys": [
                {"time": 0.0, "pose": "into_hang_behind", "reach": ["upper_arm"]},
                {"time": 0.2, "pose": "hang_behind"},
                {"time": 0.4, "pose": "hang_behind"},
            ],
        },
        # placed by gravity where its keys stop, the hands pinned on the bar by the arms that reach: turned about the
        # line through them; a key passed takes none of its pose's, a key's own `plumb` over its pose's, and the turn
        # eases between the keys, out to none at the last
        "plumb_on_a_bar": {
            "setup": "pullup_bar",
            "keys": [
                {"time": 0.0, "pose": "chin_up_hang", "reach": ["upper_arm"], "plumb": True},
                {"time": 0.1, "pose": "hang_legs_forward", "pass": True},
                {"time": 0.2, "pose": "hang_legs_forward"},
                {"time": 0.3, "pose": "hang_legs_forward", "plumb": False},
            ],
        },
        # rings that move between keys, the arms reaching them: the hands held where the rings are in each frame, on the
        # spheres their taut straps hold them on (ADR 40)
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
    pose.check(data, "ports")
    return data


def _round(values):
    return (np.round(np.asarray(values, float), DIGITS) + 0.0).tolist()  # + 0.0: no -0.0


def _tidy(value):
    value = round(float(value), DIGITS) + 0.0
    return int(value) if value.is_integer() else value


def _rotations(skeleton, q):
    """Rotations of a pose in the metadata's form: every joint that leaves the rest pose, by name."""
    return {skeleton.names[j]: _round(q[j]) for j in range(len(q)) if abs(q[j][3]) < 1 - 1e-9}


def _frames(skeleton, q):
    """Rotations of a clip's frames as baked.json has them: every joint that leaves the rest pose in some frame."""
    return {name: _round(q[:, j]) for j, name in enumerate(skeleton.names) if (np.abs(q[:, j, 3]) < 1 - 1e-9).any()}


def _motion(skeleton, data):
    """A pose.Motion of the motion file `data` (public form) alone, read as `pose.load` reads a file; nothing hangs."""
    return pose.Motion(skeleton, [pose.short_form(data)], anchors=anchors.load(skeleton))


def _rings(skeleton, motion, setup, hold, q, root):
    """{"rings": {ring id: {"ring": {translation, rotation}, "strap": {rotation, stretch}}}, "bands": {band id: {from,
    to, radius}}} of the rings and bands of a pose's setup as drawn (ADR 40): the nodes `ring` and `strap` under
    each ring's node, which stands at the ring's `at`; a band's ends and radius."""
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


def _resting(motion, holds):
    """Anchors of these holds (the metadata's form) that rest on a plane with their surface."""
    return {
        name
        for hold in holds
        for name, entry in hold.items()
        if entry["kind"] == "plane" and (motion.anchors[name].joint is None or motion.anchors[name].within)
    }


def _limits(motion):
    """{"poses": {pose: {level: [{"rule", "of", "by"}]}}, "room": [...]}: what the angles of each pose lie outside of
    (limits.Together.outside), {} for a pose inside, those of EASED at both levels; and how far the rotations of ROOMS
    may go."""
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


def reference(m, data):
    """The reference data of the motion file `data` (public form) on the rigged model `m`: `data` and what the
    pipeline makes of each of its poses and clips, from `data` alone."""
    sk = m.skeleton
    motion = _motion(sk, data)
    resting, poses, clips = set(), {}, {}
    for name, spec in motion.poses.items():
        q, _ = motion.local(name)
        placed, root = anchors.place_pose(m, motion, name)
        setup, hold = anchors.pose_hold(motion, name)
        resting |= _resting(motion, [hold or {}])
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
        placed, root = anchors.place_clip(m, motion, name, q, lift)
        resting |= _resting(motion, [entry["hold"] for entry in holds])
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
    surface = {name: fixtures._surface(sk, m.layers, motion.anchors[name]) for name in sorted(resting)}
    points = {fixtures.FLOOR: sum(len(range(0, len(layer.V), FLOOR_STEP)) for layer in m.layers.values())}
    points.update({name: len(s["weights"]) // 4 for name, s in surface.items()})
    surfaces = {"vertices": {name: len(layer.V) for name, layer in m.layers.items()}, "floorStep": FLOOR_STEP}
    return {
        "motion": data,
        "surfaces": {**surfaces, "points": points},
        "poses": poses,
        "clips": clips,
        "limits": _limits(motion),
    }


def write(path, m, motion):
    path.write_text(examples.dumps(reference(m, cases(motion))), encoding="utf-8", newline="\n")
