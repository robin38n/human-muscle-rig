"""Poses and clips from rig/motion/: anatomical angles -> joint rotations -> skinned positions.

Quaternions are (x, y, z, w). The named rotations of a joint compose in the order joints.yaml lists
them, the first being the outermost. Motion files are JSON in the public form of schema/motion.schema.json,
or YAML in that form or in the short form of rig/motion/ (`public_form`); the pipeline works on the short form.
"""

import copy
import functools
import itertools
import json
from pathlib import Path
from typing import NamedTuple

import jsonschema
import numpy as np
import yaml
from scipy.spatial import cKDTree

from . import props
from .paths import BODIES, BODY, RIG, ROOT, build_of

FPS = 30
IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])
SECTIONS = ("poses", "clips", "setups", "anchors")
NOT_ANGLES = ("lift", "hang", "public", "setup", "hold", "reach", "plumb")  # entries of a pose that turn no joint
KEYWORDS = ("base", "setup", "hold", "lift", "hang", "reach", "plumb")  # entries of a pose in either form, not angles
SUFFIXES = (".yaml", ".yml", ".json")  # motion files
SCHEMA = ROOT / "schema" / "motion.schema.json"
DIGITS = 4  # decimals of the angles the pipeline works out for a resolved pose (hanging limbs)


def quat(axis, degrees):
    half = np.radians(degrees) / 2
    return np.append(np.asarray(axis, float) * np.sin(half), np.cos(half))


def qmul(a, b):
    ax, ay, az, aw = np.moveaxis(np.asarray(a), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b), -1, 0)
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    )


def slerp(a, b, t):
    a, b = np.asarray(a, float), np.asarray(b, float)
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    dot = np.clip(np.abs(dot), 0, 1)
    theta = np.arccos(dot)
    near = theta < 1e-5
    s = np.where(near, 1.0, np.sin(theta))
    out = np.where(near, a + t * (b - a), (np.sin((1 - t) * theta) * a + np.sin(t * theta) * b) / s)
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def qmat(q):
    x, y, z, w = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def qconj(q):
    return np.asarray(q, float) * np.array([-1.0, -1.0, -1.0, 1.0])


def qrotate(q, v):
    return qmat(q) @ np.asarray(v, float)


def mat_quat(R):
    """Quaternion of a rotation matrix."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], 4 * w * w]) / (4 * w)
    i = int(np.argmax(np.diag(R)))  # a half turn: take the axis from the largest diagonal entry
    j, k = (i + 1) % 3, (i + 2) % 3
    r = np.sqrt(max(0.0, 1 + R[i, i] - R[j, j] - R[k, k]))
    out = np.zeros(4)
    out[i], out[j], out[k], out[3] = r / 2, (R[j, i] + R[i, j]) / (2 * r), (R[k, i] + R[i, k]) / (2 * r), 0.0
    return out


def arc(a, b):
    """Rotation that turns direction a into direction b by the shortest way."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis = np.cross(a, b)
    length = np.linalg.norm(axis)
    if length < 1e-12:
        return IDENTITY.copy()
    return quat(axis / length, np.degrees(np.arctan2(length, a @ b)))


def _through(poses, times, k, first, last, t):
    """Rotations (J, 4) at time t between keys k and k + 1 on the Catmull-Rom curve through the keys first..last.

    Barry and Goldman's form, with slerps in place of straight lines, so that it holds for rotations. Beyond the
    first and the last key the curve sees a key with the same pose, mirrored in time.
    """
    p1, p2, t1, t2 = poses[k], poses[k + 1], times[k], times[k + 1]
    p0, t0 = (poses[k - 1], times[k - 1]) if k > first else (p1, 2 * t1 - t2)
    p3, t3 = (poses[k + 2], times[k + 2]) if k + 1 < last else (p2, 2 * t2 - t1)
    a1 = slerp(p0, p1, (t - t0) / (t1 - t0))
    a2 = slerp(p1, p2, (t - t1) / (t2 - t1))
    a3 = slerp(p2, p3, (t - t2) / (t3 - t2))
    b1 = slerp(a1, a2, (t - t0) / (t2 - t0))
    b2 = slerp(a2, a3, (t - t1) / (t3 - t1))
    return slerp(b1, b2, (t - t1) / (t2 - t1))


@functools.cache
def _validator():
    return jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))


def check(data, where):
    """Raise a ValueError naming `where` if `data` is not a motion file in the public format."""
    error = jsonschema.exceptions.best_match(_validator().iter_errors(data))
    if error is not None:
        at = "/".join(str(part) for part in error.absolute_path)
        raise ValueError(f"{where}: {at + ': ' if at else ''}{error.message}")


def examples(body=BODY):
    """The motion files of the examples on a body: rig/motion/, or what `carry.examples` made of it for another one."""
    return RIG / "motion" if body == BODIES[0] else build_of(body) / "motion.json"


def _again(names):
    """The index of the first of these names that an earlier one is already, or None."""
    return next((k for k, name in enumerate(names) if name in names[:k]), None)


def _object(pairs):
    """An object of a JSON motion file, each name in it given once: json keeps the last of two without a word."""
    if (k := _again([name for name, _ in pairs])) is not None:
        raise ValueError(f"{pairs[k][0]!r} is given twice")
    return dict(pairs)


class _Yaml(yaml.SafeLoader):
    """YAML read as `_object` reads JSON."""

    def compose_mapping_node(self, anchor):
        node = super().compose_mapping_node(anchor)
        if (k := _again([key.value for key, _ in node.value])) is not None:
            key = node.value[k][0]
            raise yaml.MarkedYAMLError(problem=f"{key.value!r} is given twice", problem_mark=key.start_mark)
        return node


def read(file, strict=False):
    """One motion file in the short form, with an empty section or entry as {}; `strict`: checked against the format
    first, a JSON file as it is and a YAML file in the public form (the pipeline's own checks of poses and clips come
    later, when they are used)."""
    file = Path(file)
    with open(file, encoding="utf-8") as f:
        try:
            data = (json.load(f, object_pairs_hook=_object) if file.suffix == ".json" else yaml.load(f, _Yaml)) or {}
        except (yaml.YAMLError, ValueError) as problem:
            raise ValueError(f"{file.name}: {problem}") from None
    if isinstance(data, dict):
        for section in SECTIONS:
            if section in data:
                entries = data[section] or {}
                data[section] = {n: e or {} for n, e in entries.items()} if isinstance(entries, dict) else entries
    if strict:
        check(data if file.suffix == ".json" else public_form(data), file.name)
    elif unknown := set(data) - {*SECTIONS, "$schema", "body"}:
        raise ValueError(f"{file.name}: unknown section {sorted(unknown)[0]!r}")
    return short_form(data)


def load(path, strict=False):
    """{section: {name: entry}} of one motion file, or of every motion file in a folder taken together, and `body` where
    they are written on another body than the male one."""
    path = Path(path)
    merged = {section: {} for section in SECTIONS}
    bodies = set()
    for file in sorted(p for p in path.iterdir() if p.suffix in SUFFIXES) if path.is_dir() else [path]:
        data = read(file, strict)
        bodies.add(data.get("body", BODIES[0]))
        if len(bodies) > 1:
            raise ValueError(f"{file.name}: on the {data.get('body', BODIES[0])} body, others of its folder are not")
        for section in SECTIONS:
            for name, entry in data.get(section, {}).items():
                if name in merged[section]:
                    raise ValueError(f"{file.name}: {section} already has {name!r}")
                merged[section][name] = entry
    return merged if bodies <= {BODIES[0]} else {**merged, "body": bodies.pop()}


def _entries(data, pose, clip):
    """`data` with each pose and clip passed through `pose(name, spec)` and `clip(spec)`; what does not have the shape
    of a motion file is left as it is, for the schema to name."""
    if not isinstance(data, dict):
        return data
    out = dict(data)
    for section, change in (("poses", pose), ("clips", clip)):
        if isinstance(data.get(section), dict):
            out[section] = {n: change(n, e) if isinstance(e, dict) else e for n, e in data[section].items()}
    return out


def _hold(hold, target):
    return {anchor: target(t) for anchor, t in hold.items()} if isinstance(hold, dict) else hold


def public_form(data):
    """A motion file in the public form (schema/motion.schema.json), from one in the short form of rig/motion/ or in
    the public form already, which stays as it is. The short form writes a pose's angles beside its keywords (a list
    on a chain among them), a key as [time, pose] or [time, pose, options], a target as a string (a prop's id, `floor`
    or `pin`), `check_at` for `checkAt` and `let_go` for `letGo`; `public`, the repo's mark for a pose that ships in
    the metadata, is left out."""

    def target(written):
        if isinstance(written, str):
            return {"pin": True} if written == "pin" else {"prop": written}
        return written

    def pose(name, spec):
        out = {}
        for entry, value in spec.items():
            if entry == "public":
                continue
            if entry == "hold":
                out[entry] = _hold(value, target)
            elif entry in ("angles", "chains") and isinstance(value, dict):
                for joint, rotations in value.items():
                    out.setdefault(entry, {})[joint] = dict(rotations) if isinstance(rotations, dict) else rotations
            elif entry in KEYWORDS or not isinstance(value, dict):
                out[entry] = value
            else:  # the angles of a joint, of twins or of a chain
                for rotation, v in value.items():
                    section = out.setdefault("chains" if isinstance(v, list) else "angles", {})
                    section.setdefault(entry, {})[rotation] = v
        return out

    def key(written):
        options = written[2] if isinstance(written, list) and len(written) == 3 else {}
        if isinstance(written, list) and len(written) in (2, 3) and isinstance(options, dict):
            written = {"time": written[0], "pose": written[1], **options}
        if isinstance(written, dict) and "hold" in written:
            written = {**written, "hold": _hold(written["hold"], target)}
        if isinstance(written, dict) and "let_go" in written:
            written = {("letGo" if o == "let_go" else o): v for o, v in written.items()}
        return written

    def clip(name, spec):
        out = {("checkAt" if entry == "check_at" else entry): value for entry, value in spec.items()}
        if isinstance(out.get("keys"), list):
            out["keys"] = [key(k) for k in out["keys"]]
        return out

    return _entries(data, pose, clip)


def short_form(data):
    """A motion file in the short form that the pipeline works on, from one in the public form or in the short form
    already, which stays as it is: `public_form` undone, `public` kept."""

    def target(written):
        return "pin" if written == {"pin": True} else written

    def pose(name, spec):
        out = {}
        for entry, value in spec.items():
            if entry in ("angles", "chains") and isinstance(value, dict):
                for joint, rotations in value.items():
                    given = out.get(joint, {})
                    if twice := sorted(set(given) & set(rotations)):
                        raise ValueError(f"pose {name}: {joint}.{twice[0]} is given in both angles and chains")
                    out[joint] = {**given, **rotations}
            else:
                out[entry] = _hold(value, target) if entry == "hold" else value
        return out

    def key(written):
        if isinstance(written, dict):
            options = {("let_go" if o == "letGo" else o): v for o, v in written.items() if o not in ("time", "pose")}
            written = [written.get("time"), written.get("pose"), *([options] if options else [])]
        if isinstance(written, list) and len(written) == 3 and isinstance(written[2], dict) and "hold" in written[2]:
            written = [*written[:2], {**written[2], "hold": _hold(written[2]["hold"], target)}]
        return written

    def clip(name, spec):
        out = {("check_at" if entry == "checkAt" else entry): value for entry, value in spec.items()}
        if isinstance(out.get("keys"), list):
            out["keys"] = [key(k) for k in out["keys"]]
        return out

    return _entries(data, pose, clip)


def based(poses, name, above=()):
    """A pose with the entries of its `base` filled in; whether it is public is never taken over."""
    spec = poses[name]
    if "base" not in spec:
        return dict(spec)
    if spec["base"] not in poses:
        raise ValueError(f"pose {name}: base {spec['base']!r} does not exist")
    if spec["base"] in (name, *above):
        raise ValueError(f"pose {name}: its base leads back to itself")
    out = {key: value for key, value in based(poses, spec["base"], (name, *above)).items() if key != "public"}
    out.update({key: value for key, value in spec.items() if key != "base"})
    return out


class Motion:
    """Poses, clips and equipment setups for one skeleton.

    path: a motion file or a folder of them, what `load` made of one, or a list of such; a name in a later one replaces
    the same name in those before it (files of one folder may use a name once). Default: the examples. All of them are
    written on the skeleton's body (`carry.motion` makes one of another body's).
    """

    def __init__(self, skeleton, path=None, body=None, anchors=None):
        self.skeleton = skeleton
        self.body = body  # with a body, hanging limbs rest against it instead of passing through
        self.anchors = anchors or {}  # {name: anchors.Anchor}: what the holds of poses and clips may name
        data = {section: {} for section in SECTIONS}
        path = examples(skeleton.body) if path is None else path
        for part in path if isinstance(path, (list, tuple)) else [path]:
            part = part if isinstance(part, dict) else load(part)
            if (on := part.get("body", BODIES[0])) != skeleton.body:
                raise ValueError(f"a motion file of the {on} body on the {skeleton.body} one: carry it first (ADR 43)")
            for section in SECTIONS:
                data[section].update(part.get(section, {}))
        self.written = data["poses"]  # as the files write them, before `base` is filled in
        self.poses = {name: based(data["poses"], name) for name in data["poses"]}
        self.clips = data["clips"]
        self.setups = props.load(data["setups"])
        self.own_anchors = data["anchors"]  # as the files write them; their places join `anchors` (ADR 28)
        if self.own_anchors:
            from . import anchors as places  # it needs this module

            if taken := sorted(set(places.parse(skeleton, self.own_anchors)) & set(self.anchors)):
                raise ValueError(
                    f"anchor {taken[0]!r} is the rig's: an anchor of a motion file needs a name of its own"
                )
            self.anchors = {**self.anchors, **places.parse(skeleton, self.own_anchors)}
        self._solved = {}

    @property
    def mark(self):
        """What a motion file of this skeleton's body says of it (`body`): nothing for the male one."""
        return {} if self.skeleton.body == BODIES[0] else {"body": self.skeleton.body}

    @property
    def public(self):
        """Names of the poses that ship in the metadata; the others are keys of clips or bases."""
        return [name for name, spec in self.poses.items() if spec.get("public")]

    @classmethod
    def of(cls, m):
        """The poses and clips of the project for a built model."""
        from . import anchors  # it needs this module

        return cls(m.skeleton, body=Body(m), anchors=anchors.load(m.skeleton))

    def only(self, poses=(), clips=()):
        """The same motion with only these poses and clips and the poses that the clips' keys name. Their entries are
        the same, so what either has solved holds for both."""
        keyed = {key[1] for name in clips for key in self.clips[name]["keys"]}
        kept = {name: spec for name, spec in self.poses.items() if name in {*poses, *keyed}}
        return self._with(kept, {name: spec for name, spec in self.clips.items() if name in set(clips)}, self._solved)

    def replaced(self, poses=None, clips=None):
        """The same motion with these poses ({name: entry}, without `base`) and clips in place of those of the same
        names or beside them, solved anew."""
        out = self._with({**self.poses, **(poses or {})}, {**self.clips, **(clips or {})}, {})
        out.written = {**self.written, **(poses or {})}
        return out

    def _with(self, poses, clips, solved):
        out = copy.copy(self)
        out.poses, out.clips, out._solved = poses, clips, solved
        return out

    def resolved(self, name):
        """A pose as an entry of a motion file (short form) that needs nothing else: no `base`, every joint by its own
        name (chains and twins spelled out, in the order of the skeleton) and, in place of `hang`, the angles the
        pipeline found for the hanging limbs. `Rig.solve` in viewer/src/engine/rig.ts takes it as it is and gives the
        same rotations."""
        sk = self.skeleton
        spec = self.poses[name]
        angles, q, hung = self._given(spec, f"pose {name}")
        for j in hung:
            angles[sk.names[j]] = decompose(sk.axes[sk.names[j]], q[j])
        out = {key: spec[key] for key in ("public", "setup", "hold", "reach", "lift", "plumb") if key in spec}
        for joint in sk.names:
            if joint in angles:
                out[joint] = {rotation: _tidy(v) for rotation, v in angles[joint].items()}
        alike = np.abs(np.sum(self.solve(out) * self.local(name)[0], axis=1))
        if (worst := float(np.degrees(2 * np.arccos(np.clip(alike.min(), 0, 1))))) > 1e-3:
            raise ValueError(f"pose {name}: resolved, a joint turns {worst:.4f} degrees off")
        return out

    def angles(self, spec, label="pose"):
        """{joint: {rotation name: degrees}} as written in a pose, with chains and twins spelled out."""
        sk = self.skeleton
        angles = {}
        for target, rotations in spec.items():
            if target in NOT_ANGLES:
                continue
            try:
                joints = sk.joints(target)
            except KeyError as problem:
                raise ValueError(f"{label}: {problem.args[0]}") from None
            for name, value in rotations.items():
                values = [value] * len(joints) if np.isscalar(value) else value
                if len(values) != len(joints):
                    raise ValueError(f"{label}: {target}.{name} needs {len(joints)} angles")
                for joint, v in zip(joints, values):
                    if name not in sk.axes[joint]:
                        raise ValueError(f"{label}: {joint} has no rotation {name!r}")
                    angles.setdefault(joint, {})
                    angles[joint][name] = angles[joint].get(name, 0.0) + float(v)
        return angles

    def _compose(self, joint, angles):
        q = IDENTITY
        for name, axis in self.skeleton.axes[joint].items():
            if angles.get(name):
                q = qmul(q, quat(axis, angles[name]))
        return q

    def _child(self, joint):
        """First child of a joint that is not an in-between joint."""
        sk = self.skeleton
        helpers = {h for between in sk.eases.values() for h in between}
        return next(j for j, p in enumerate(sk.parents) if p == joint and j not in helpers)

    def _shoulder_rhythm(self, angles, q):
        """Turn shoulder blade and collarbone with a raised arm: up, or down for an arm behind the trunk.

        The arm keeps the direction it was given.
        """
        sk = self.skeleton
        rule = sk.config.get("drivers", {}).get("shoulder_rhythm")
        if not rule:
            return

        def rhythm(degrees):
            return float(np.clip((degrees - rule["from"]) * rule["share"], 0, rule["limit"]))

        for side in ("_r", "_l"):
            arm = sk.index(rule["arm"] + side)
            bone = sk.positions[self._child(arm)] - sk.positions[arm]
            bone /= np.linalg.norm(bone)
            direction = qrotate(q[arm], bone)
            lifted = np.degrees(np.arccos(np.clip(bone @ direction, -1, 1)))
            behind = np.degrees(np.arcsin(np.clip(-direction[2], 0, 1)))  # behind the plane of the shoulders
            turn = rhythm(lifted) - 2 * rhythm(behind)  # once to cancel the lift, once to turn the blade down
            girdle = []
            for target, part in rule["split"].items():
                joint, name = target.split(".")
                joint += side
                driven = dict(angles.get(joint, {}))
                driven[name] = driven.get(name, 0.0) + turn * part
                q[sk.index(joint)] = self._compose(joint, driven)
                girdle.append(sk.index(joint))
            carried = IDENTITY  # rotation of the girdle joints, from the trunk outwards
            for joint in sorted(girdle):
                carried = qmul(carried, q[joint])
            q[arm] = qmul(qconj(carried), q[arm])

    def _follow(self, q):
        """Turn the joints that only follow another one: by the shortest way to the point they keep pointing at."""
        sk = self.skeleton
        for joint, (leader, point) in sk.follows.items():
            if sk.parents[joint] != sk.parents[leader]:
                raise ValueError(f"{sk.names[joint]} can only follow a joint with the same parent")
            moved = qrotate(q[leader], point - sk.positions[leader]) + sk.positions[leader]
            q[joint] = arc(point - sk.positions[joint], moved - sk.positions[joint])

    def _ease(self, q):
        """In-between joints take equal shares of their joint's rotation."""
        for joint, between in self.skeleton.eases.items():
            for step, helper in enumerate(between, start=1):
                q[helper] = slerp(IDENTITY, q[joint], step / (len(between) + 1))
        return q

    def _hang(self, q, joints):
        """Let limbs hang: straight down from their joint, swung out just far enough to clear the body.

        The rotations the pose gives such a joint apply on top (a twist, for instance).
        """
        sk = self.skeleton
        down = np.array([0.0, -1.0, 0.0])
        world = world_matrices(sk, q)
        limbs = [j for joint in joints for j in (joint, int(sk.mirror[joint]))]
        blocked = self.body.obstacle(self._ease(q.copy()), limbs) if self.body else None
        for joint in joints:
            twin = int(sk.mirror[joint])
            bone = sk.positions[self._child(joint)] - sk.positions[joint]
            from_world = qconj(mat_quat(world[sk.parents[joint], :3, :3]))
            given = q[joint].copy()
            out = (world[joint, :3, 3] - world[twin, :3, 3]) * [1.0, 0.0, 1.0]  # away from the body, level

            def swung(tilt, given=given, bone=bone, from_world=from_world, out=out):
                t = np.radians(tilt)
                direction = np.cos(t) * down + np.sin(t) * out / max(np.linalg.norm(out), 1e-9)
                return qmul(arc(bone, qrotate(from_world, direction)), given)

            def touches(tilt, joint=joint):
                trial = q.copy()
                trial[joint] = swung(tilt)
                return self.body.touches(self._ease(trial), joint, blocked)

            tilt = 0.0
            if blocked is not None and twin != joint:
                steps = np.arange(90.0, -1.0, -3.0)  # from well clear of the body inwards
                hit = next((k for k, a in enumerate(steps) if touches(a)), None)
                if hit:
                    inside, tilt = steps[hit], steps[hit - 1]
                    for _ in range(5):
                        middle = (inside + tilt) / 2
                        inside, tilt = (middle, tilt) if touches(middle) else (inside, middle)
            q[joint] = swung(tilt)

    def _given(self, spec, label):
        """Named angles of a pose, the joint rotations they give with the hanging limbs let down, and those joints."""
        sk = self.skeleton
        angles = self.angles(spec, label)
        q = np.array([self._compose(joint, angles.get(joint, {})) for joint in sk.names])
        hung = [sk.index(j) for target in spec.get("hang", ()) for j in sk.joints(target)]
        if hung:
            self._hang(q, hung)
        return angles, q, hung

    def solve(self, spec, label="pose"):
        """Local joint rotations (J, 4) of a pose given as in rig/motion/, with everything the sampler adds."""
        angles, q, _ = self._given(spec, label)
        self._shoulder_rhythm(angles, q)
        self._follow(q)
        return self._ease(q)

    def local(self, pose_name):
        """Local joint rotations (J, 4) of a pose and the height at which its lowest point rests."""
        if pose_name not in self._solved:
            spec = self.poses[pose_name]
            self._solved[pose_name] = (self.solve(spec, f"pose {pose_name}"), float(spec.get("lift", 0.0)))
        q, lift = self._solved[pose_name]
        return q.copy(), lift

    def sample(self, clip_name):
        """Baked clip: times (F,), local rotations (F, J, 4), lift (F,).

        From key to key every joint is slerped with an ease in and out, so the motion stops at each key. A key
        written with {pass: true} does not stop it: from the key before it that stops to the next that stops, the
        keys share one ease, and the joints follow a smooth curve through them (Catmull-Rom, built from slerps).
        The figure is in a passed key's pose where that shared, eased clock shows the key's time.
        """
        cached = ("sample", clip_name)
        if cached in self._solved:
            times, frames, lift = self._solved[cached]
            return times.copy(), frames.copy(), lift.copy()
        keys = self.clips[clip_name]["keys"]
        key_times = np.array([key[0] for key in keys], float)
        if key_times[0] != 0 or (np.diff(key_times) <= 0).any():
            raise ValueError(f"clip {clip_name}: the keys begin at 0 s and follow each other in time")
        if missing := [f"{key[1]!r} at {key[0]} s" for key in keys if key[1] not in self.poses]:
            raise ValueError(f"clip {clip_name}: no pose {', '.join(missing)}")
        duration = keys[-1][0]
        times = np.arange(int(round(duration * FPS)) + 1) / FPS
        poses = [self.local(key[1]) for key in keys]
        more = [key[2] if len(key) > 2 else {} for key in keys]
        hops = [entry.get("hop", 0.0) for entry in more]
        stops = [k for k, entry in enumerate(more) if not entry.get("pass")]
        if stops[0] != 0 or stops[-1] != len(keys) - 1:
            raise ValueError(f"clip {clip_name}: the motion stops at its first and last key; they cannot pass")
        frames = np.empty((len(times), len(self.skeleton.names), 4))
        lift = np.empty(len(times))
        for f, t in enumerate(times):
            run = int(np.clip(np.searchsorted(key_times[stops], t, side="right") - 1, 0, len(stops) - 2))
            a, b = stops[run], stops[run + 1]
            s = np.clip((t - key_times[a]) / (key_times[b] - key_times[a]), 0, 1)
            u = s * s * (3 - 2 * s)  # ease in and out
            if b == a + 1:
                k, v = a, u
                frames[f] = slerp(poses[k][0], poses[k + 1][0], u)
            else:
                clock = key_times[a] + u * (key_times[b] - key_times[a])
                k = a + int(np.clip(np.searchsorted(key_times[a : b + 1], clock, side="right") - 1, 0, b - a - 1))
                v = (clock - key_times[k]) / (key_times[k + 1] - key_times[k])
                frames[f] = _through([p for p, _ in poses], key_times, k, a, b, clock)
            # a hop is a throw: a parabola in time
            s = np.clip((t - key_times[k]) / (key_times[k + 1] - key_times[k]), 0, 1)
            lift[f] = (1 - v) * poses[k][1] + v * poses[k + 1][1] + hops[k + 1] * 4 * s * (1 - s)
        self._solved[cached] = (times, frames, lift)
        return times.copy(), frames.copy(), lift.copy()


class Body:
    """Surface points of a model, for the one contact rule of the poses: what hangs rests against the body."""

    MARGIN = 0.01  # metres a hanging limb keeps from the rest of the body
    TOUCHING = 3  # points that have to come closer than that before it counts

    def __init__(self, m, step=3, probes=400):
        self.skeleton = m.skeleton
        layers = list(m.layers.values())
        self.V = np.concatenate([la.V[::step] for la in layers]).astype(np.float64)
        self.joints = np.concatenate([la.joints[::step] for la in layers])
        self.weights = np.concatenate([la.weights[::step] for la in layers])
        self.probes = probes

    def _limb(self, joint):
        """A joint, its in-between joints and everything hanging on them."""
        sk = self.skeleton
        limb = {joint, *sk.eases.get(joint, ())}
        for j, parent in enumerate(sk.parents):  # parents come before their children
            if parent in limb:
                limb.add(j)
        return limb

    def _posed(self, q, pick):
        matrices = skin_matrices(self.skeleton, world_matrices(self.skeleton, q))
        return skin(self.V[pick], self.joints[pick], self.weights[pick], matrices)

    def obstacle(self, q, limbs):
        """The posed body without the given limbs, ready for distance queries."""
        own = set().union(*(self._limb(j) for j in limbs))
        return cKDTree(self._posed(q, ~np.isin(self.joints[:, 0], list(own))))

    def touches(self, q, joint, obstacle):
        """Whether what hangs below a joint (the forearm and hand of an arm) comes too close to the obstacle."""
        below = self._limb(joint) - {joint, *self.skeleton.eases.get(joint, ())}
        pick = np.flatnonzero(np.isin(self.joints[:, 0], list(below)))
        pick = pick[:: max(1, len(pick) // self.probes)]
        near = obstacle.query(self._posed(q, pick), distance_upper_bound=self.MARGIN)[0]
        return int((near < self.MARGIN).sum()) >= self.TOUCHING


def _tidy(value):
    value = round(float(value), DIGITS) + 0.0  # + 0.0: no -0.0
    return int(value) if value.is_integer() else value


def rounded(values):
    """Values as the files hold a point or a direction: to six decimals, a micrometre, and without -0.0."""
    return [round(float(v), 6) + 0.0 for v in values]


def decompose(axes, q):
    """Named angles in degrees whose rotations, composed in order, give the rotation q: the exact solution nearest to
    the rest pose that a fit from there or from a coarse grid finds, else the closest found.

    axes: {name: unit axis}, the first outermost. With four rotations for three degrees of freedom (the upper arm's
    `horizontal`) the first is left out, at 0, where the other three give q, as `Rig.decompose` in the viewer reads an
    arm.
    """
    from scipy.optimize import least_squares

    q = np.asarray(q, float)

    def compose(names, theta):
        out = IDENTITY
        for name, angle in zip(names, theta):
            out = qmul(out, quat(axes[name], angle))
        return out

    def residual(theta, names):
        c = compose(names, theta)
        return c - np.sign(c @ q or 1.0) * q

    best = None
    for names in [list(axes)[1:], list(axes)] if len(axes) > 3 else [list(axes)]:
        for seed in itertools.product((0.0, -90.0, 90.0), repeat=len(names)):
            theta = least_squares(residual, seed, args=(names,), xtol=1e-15, ftol=1e-15, gtol=1e-15).x
            theta = (theta + 180.0) % 360.0 - 180.0
            error = float(np.linalg.norm(residual(theta, names)))
            if best is None or error < best[0]:
                best = (error, dict(zip(names, theta.tolist())))  # a rotation left out stays 0
            if error < 1e-10:
                return best[1]
    return best[1]


def world_matrices(skeleton, local_q, root_translation=(0.0, 0.0, 0.0), joints=None):
    """Joint world matrices (J, 4, 4) for local rotations; joints keep their rest offsets. With `joints`, only those
    and the joints they hang from are worked out, the others are left zero."""
    offsets = skeleton.offsets.copy()
    offsets[0] = offsets[0] + np.asarray(root_translation)
    R = qmat(local_q)
    world = np.zeros((len(skeleton.names), 4, 4))
    needed = None
    if joints is not None:
        needed = set()
        for j in joints:
            while j >= 0 and j not in needed:
                needed.add(j)
                j = skeleton.parents[j]
    for j, parent in enumerate(skeleton.parents):
        if needed is not None and j not in needed:
            continue
        local = np.eye(4)
        local[:3, :3] = R[j]
        local[:3, 3] = offsets[j]
        world[j] = local if parent < 0 else world[parent] @ local
    return world


def skin_matrices(skeleton, world):
    """World matrix times inverse bind matrix for every joint."""
    inverse_bind = np.tile(np.eye(4), (len(skeleton.names), 1, 1))
    inverse_bind[:, :3, 3] = -skeleton.positions
    return world @ inverse_bind


def skin(V, joints, weights, matrices):
    """Linear blend skinning: positions (n, 3) with (n, k) joint indices and weights."""
    homogeneous = np.concatenate([V, np.ones((len(V), 1))], axis=1)
    out = np.zeros((len(V), 3))
    for k in range(joints.shape[1]):
        M = matrices[joints[:, k]]
        out += weights[:, k : k + 1] * np.einsum("nij,nj->ni", M[:, :3, :], homogeneous)
    return out


def floor_offset(skeleton, layers, local_q, lift=0.0, step=3):
    """Root translation that rests the lowest point of the posed figure `lift` metres above the floor."""
    matrices = skin_matrices(skeleton, world_matrices(skeleton, local_q))
    low = min(
        skin(la.V[::step].astype(np.float64), la.joints[::step], la.weights[::step], matrices)[:, 1].min()
        for la in layers.values()
    )
    return np.array([0.0, lift - low, 0.0])


MET = 1e-6  # metres: holds a translation meets this closely leave the figure as it is turned
TURNS = 50  # Gauss-Newton steps at most; ends sooner on a step under 1e-12 radians or no closer to the holds


def turned(local_q, turn):
    """Local rotations with the root's turned by `turn` (applied on top of it, about the root)."""
    if np.array_equal(turn, IDENTITY):
        return local_q
    out = np.array(local_q, float)
    out[0] = qmul(turn, out[0])
    return out


def _translation(skeleton, layers, local_q, held, near, weights):
    """Least-squares root translation for the holds (each counted by its weight), the held points without it, and the
    system's matrix."""
    world = world_matrices(skeleton, local_q)
    A, b, points = np.zeros((3, 3)), np.zeros(3), []
    for (anchor, target), w in zip(held, weights):
        points.append(anchor.at(skeleton, layers, world, target))
        A += w * w * target.fixes
        b += w * w * target.fixes @ (target.point - points[-1])
    return near + np.linalg.pinv(A, rcond=1e-9, hermitian=True) @ (b - A @ near), np.array(points), A, world[0, :3, 3]


SOFT = 1e-3  # what a hold of a limb that reaches counts in the placement, beside holds that no limb reaches


def placement(skeleton, layers, local_q, lift=0.0, held=(), near=(0.0, 0.0, 0.0), turn=IDENTITY, soft=()):
    """Turn (quaternion) of the root and root translation (3,) that put the posed figure in its place.

    held: [(anchor, target)], places on the body (anchors.py) and where each is held (props.Target). The
    translation brings them there as well as a translation can, by least squares. If that leaves a hold
    unmet (hands and feet on the floor at once), the figure also turns about its root: the root's rotation
    is solved together with the translation (Gauss-Newton on the turn, the translation solved anew for
    each). Bending the figure is up to the pose. In directions that no target fixes, such as along a bar,
    the root stays at `near` and turned by `turn`; the turn applies on top of the root's own rotation
    (`turned`). Without holds the lowest point of the figure rests `lift` metres above the floor. A figure held by its
    whole surface alone on a level plane (`lying`) comes to rest on what touches it instead (`rest`).

    soft: names of the anchors that limbs reach (`reach`). Beside holds that no limb reaches they count SOFT as much,
    so that the root meets those first and the limbs make up the rest; all alike where every hold or none is soft.
    """
    if not held:
        return IDENTITY, floor_offset(skeleton, layers, local_q, lift)
    if lying(skeleton, held):
        return rest(skeleton, layers, local_q, *held[0], near)
    near = np.asarray(near, float)
    fixes = [target.fixes for _, target in held]
    weights = [SOFT if anchor.name in soft else 1.0 for anchor, _ in held]
    if min(weights) == SOFT == max(weights):
        weights = [1.0] * len(held)
    root, P, A, pivot = _translation(skeleton, layers, turned(local_q, turn), held, near, weights)
    last = (np.inf, turn, root)
    alike = min(weights) == max(weights)
    for _ in range(TURNS):
        residual = [w * M @ (p + root - target.point) for w, M, p, (_, target) in zip(weights, fixes, P, held)]
        worst = max(np.linalg.norm(r) for r in residual)
        if worst < MET * min(weights):  # a soft hold too is met to MET where the turn can meet it
            break
        # how far off: the worst hold, or with soft holds all of them, which the soft ones barely move
        off = worst if alike else float(np.sqrt(sum(r @ r for r in residual)))
        if off >= last[0]:  # no closer: a point that flips between two vertices, or the limit of what the turn can do
            _, turn, root = last
            break
        last = (off, turn, root)
        # a small turn w about the root moves a held point p by w x (p - pivot), and the translation follows
        moves = [np.cross(np.eye(3), p - pivot).T for p in P]  # moves[i] @ w = w x (p_i - pivot)
        follow = np.linalg.pinv(A, rcond=1e-9, hermitian=True) @ sum(
            w * w * M @ C for w, M, C in zip(weights, fixes, moves)
        )
        J = np.concatenate([w * M @ (C - follow) for w, M, C in zip(weights, fixes, moves)])
        step = -np.linalg.lstsq(J, np.concatenate(residual), rcond=1e-9)[0]
        angle = float(np.linalg.norm(step))
        if angle < 1e-12:
            break
        turn = qmul(quat(step / angle, np.degrees(angle)), turn)
        turn = turn / np.linalg.norm(turn)
        root, P, A, pivot = _translation(skeleton, layers, turned(local_q, turn), held, near, weights)
    return turn, root


REST_TOUCH = 1e-6  # metres: a vertex this near the plane touches it while a lying figure rolls
REST_STEPS = 100  # rolls at most; each brings one more vertex down, and a figure lying on its trunk rests within ten


def lying(skeleton, held):
    """Whether `held` lays the figure on a level plane by its whole surface and nothing else (`body` on the floor), so
    that it comes to rest on what touches the plane (`rest`)."""
    if len(held) != 1:
        return False
    anchor, target = held[0]
    whole = anchor.joint is None and len(anchor.region) == len(skeleton.names)
    return whole and target.kind == "plane" and target.direction[1] > 1 - 1e-9


def rest(skeleton, layers, local_q, anchor, target, near=(0.0, 0.0, 0.0)):
    """Turn (quaternion) of the root and root translation (3,) of a figure lying on the level plane of `target` with
    the surface of `anchor` (every vertex of its region): where it comes to rest, as a body settles.

    Set down on its lowest point in the tilt its own angles give it, the figure rolls about the point of what touches
    the plane that lies nearest its centre of mass seen from above, or about the edge of it on which that point lies,
    the way that lowers the centre of mass, until one more vertex comes down; and so on until the centre of mass lies
    within the convex hull of what touches (every vertex within REST_TOUCH of the plane) seen from above. The root
    stays above `near`, at the height that keeps the lowest vertex on the plane. Worked out from the frame's own
    tilt, never from the frame before, a pose rests the same way in every frame of a clip, and a loop closes.
    """
    from . import balance  # the centre of mass; balance places figures by this module

    near = np.asarray(near, float)
    world = world_matrices(skeleton, local_q, near)
    P = anchor.surface(skeleton, layers, world)
    c = balance.Mass(skeleton).centre(world)
    height = float(target.point[1])
    R, T = np.eye(3), np.array([0.0, height - P[:, 1].min(), 0.0])  # the figure's move so far: x -> R x + T
    P, c = P + T, c + T
    for _ in range(REST_STEPS):
        touching = P[:, 1] < height + REST_TOUCH
        tip = _tip(_hull(P[touching][:, [0, 2]]), c[[0, 2]])
        if tip is None:
            break
        p = np.array([tip[0][0], height, tip[0][1]])
        out = (c - p) * [1.0, 0.0, 1.0]  # level, from the pivot towards the centre of mass
        if tip[1] is not None:
            along = np.array([tip[1][0], 0.0, tip[1][1]])
            out -= (out @ along) * along
        out /= np.linalg.norm(out)
        u, w = (P - p) @ out, P[:, 1] - height
        beyond = (u > 1e-12) & ~touching
        if not beyond.any():
            break
        angle = float(np.arctan2(w[beyond], u[beyond]).min())  # the turn that brings the first of them down
        step = qmat(quat(np.cross([0.0, 1.0, 0.0], out), np.degrees(angle)))
        P, c, R, T = (P - p) @ step.T + p, step @ (c - p) + p, step @ R, step @ (T - p) + p
        down = height - P[:, 1].min()
        P[:, 1] += down
        c[1] += down
        T[1] += down
    o = skeleton.offsets[0] + near  # the root joint where the figure was set down
    root = near + R @ o + T - o
    root[[0, 2]] = near[[0, 2]]
    return mat_quat(R), root


def _hull(points):
    """Corners of the convex hull of 2-D points, counterclockwise; the two ends where they lie on a line, or the one."""
    points = np.unique(points, axis=0)  # sorted by the first coordinate, then the second
    if len(points) < 3:
        return points

    def chain(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and (
                (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0]) <= 0
            ):
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(chain(points) + chain(points[::-1]))


def _tip(corners, g):
    """Where a figure that rests on `corners` (`_hull`) tips over with its centre of mass above g: None where g lies
    within them; else the point of them nearest g and, where that lies within an edge, the edge's unit direction."""
    n = len(corners)
    if n >= 3:
        edge = np.roll(corners, -1, axis=0) - corners
        if (edge[:, 0] * (g[1] - corners[:, 1]) - edge[:, 1] * (g[0] - corners[:, 0]) >= 0).all():
            return None
    best = (np.inf, corners[0], None)
    for k in range(n if n >= 3 else n - 1):  # a segment has one edge, a point none
        a, d = corners[k], corners[(k + 1) % n] - corners[k]
        t = float(np.clip((g - a) @ d / (d @ d), 0.0, 1.0))
        dist = float(np.linalg.norm(g - a - t * d))
        if dist < best[0]:
            best = (dist, a + t * d, d / np.linalg.norm(d) if 0.0 < t < 1.0 else None)
    return best[1], best[2]


REACH_STEPS = 30  # steps of a limb's solve at most; ends sooner on a step under REACH_STILL
REACH_STILL = 1e-10  # radians
REACH_LONGEST = 0.2  # radians: a step that turns an angle further is shortened to this
REACH_SLACK = 1e-3  # a step that leaves the targets further off than this and than before is halved
REACH_HALVINGS = 12  # halvings of a step at most: a share of 1/4096 that comes no closer ends the solve
REACH_MISS = 0.005  # metres: a limb whose held anchor ends further off its target cannot reach it (as the check)
REACH_TURN = 3.0  # degrees: nor one whose sole or hand ends further off the turn it keeps (as the stance's roll)
SETTLE = 1e-4  # metres: a limb further off its target than this has root and limbs solved together
KNEE_LOCK = 90.0  # degrees of knee flexion from which the shin turns its full range; a straight knee does not turn


class Leg(NamedTuple):
    """A leg that bends to its held foot: its joints, where its heel and ball are held, and how its sole lies."""

    joints: tuple  # thigh, shin and foot
    held: tuple  # ((Anchor, Target), (Anchor, Target)): the heel and the ball
    across: np.ndarray  # unit direction across the sole at rest: level and square to the line from heel to ball
    keep: np.ndarray | None = None  # where neither is held on a plane: the across direction the sole keeps


class Arm(NamedTuple):
    """An arm that bends to its held hand: its joints, where the hand's anchor is held, and how the hand turns."""

    joints: tuple  # upper arm, forearm, the forearm's twist and hand: down to the joint the anchor moves with
    held: tuple  # ((Anchor, Target),)
    keep: tuple  # ((direction in the hand's frame, the world direction it keeps), ...)
    girdle: tuple = ()  # joints whose turn the upper arm's own rotation takes back (the shoulder rhythm's)


def leg_joints(skeleton, thigh):
    """Thigh, shin and foot of a leg: each the first child of the one before that is not an in-between joint."""
    helpers = {h for between in skeleton.eases.values() for h in between}
    out = [thigh]
    for _ in range(2):
        out.append(next(j for j, p in enumerate(skeleton.parents) if p == out[-1] and j not in helpers))
    return tuple(out)


def across(skeleton, heel, ball):
    """Unit direction across the sole at rest: level and square to the line from the heel to the ball."""
    along = (skeleton.positions[ball.joint] + ball.offset) - (skeleton.positions[heel.joint] + heel.offset)
    out = np.cross([0.0, 1.0, 0.0], along * [1.0, 0.0, 1.0])
    return out / np.linalg.norm(out)


def reach(skeleton, layers, local_q, root, legs, ranges):
    """Local rotations with every limb of `legs` bent to its held places; the root stays where it is.

    A leg: thigh, shin and foot take the angles nearest to those the frame gives them (read back by `decompose`, all
    rotations alike in radians) at which the heel and the ball are on their targets and the sole lies flat: its
    across direction square to the normal of the plane the heel or ball is held on, or, held on points (pins), as
    it was when the hold began. Each angle stays within its limit, the shin's rotation within that share of its
    limit that the knee's flexion is of KNEE_LOCK (none at a straight knee), and the knee does not straighten
    past 0 or the frame's own flexion if that is less (near straight both ways would shorten the leg).
    An arm: upper arm, forearm, its twist and hand take the angles nearest to the frame's (the upper arm's read
    together with the shoulder blade's turn, which stays as the frame has it) at which the hand's anchor is on its
    target and the hand keeps the directions of `Arm.keep`, each angle within its limit.
    Steps: the least-squares step that meets the targets to first order, plus the way towards the frame's own angles
    that leaves them met; an angle the step would take past its bound stays at the bound and the rest step again.
    Where that step turns an angle by more than REACH_LONGEST, or leaves the targets further off than before (and
    than REACH_SLACK), the step towards half the targets and half the way is taken instead, and so on, so that a
    target far off or out of reach is approached instead of jumped past. A limb that ends more than REACH_MISS off
    its target, or REACH_TURN off the turn it keeps, raises a ValueError that says so.
    """
    q, missed, _ = _bend(skeleton, layers, local_q, root, legs, ranges)
    if problem := _problem(skeleton, missed):
        raise ValueError(problem)
    return q


def _bend(skeleton, layers, local_q, root, legs, ranges):
    """Local rotations with the limbs bent (`reach`), per limb how far it ends off (metres, anchor, degrees), and
    the angles each ends at."""
    q, missed, angles = np.array(local_q, float), [], []
    for leg in legs:
        q, off, theta = _reach(skeleton, layers, q, root, leg, ranges)
        missed.append((leg, off))
        angles.append(theta)
    return q, missed, angles


def _problem(skeleton, missed):
    """What a limb of `_bend` that cannot reach misses, or None."""
    for leg, (metres, anchor, degrees) in missed:
        limb = skeleton.names[leg.joints[0]]
        if metres > REACH_MISS:
            return f"{limb} cannot reach: {anchor} ends {metres * 1000:.1f} mm off its target within the limits"
        if degrees > REACH_TURN:
            part = "the sole" if isinstance(leg, Leg) else "the hand"
            return f"{limb} cannot reach: {part} ends {degrees:.1f} degrees off the turn its hold asks for"
    return None


def settle(skeleton, layers, local_q, turn, root, held, legs, ranges):
    """Turn, root translation and local rotations of a frame placed by `held` (`placement` gave `turn` and `root`)
    with the limbs of `legs` bent to their targets (`reach`).

    The placement takes the limbs as the frame gives them. Where a limb then ends more than SETTLE off its target (a
    straight leg that the root was left too far from its foot), the root and the limbs are solved together: the turn
    and translation of the root and the angles of the limbs nearest to the placement's and the frame's own at which
    every hold of `held` is met and every limb keeps what it keeps (`_whole`). A limb that still cannot reach raises
    a ValueError that says so.
    """
    q, missed, angles = _bend(skeleton, layers, turned(local_q, turn), root, legs, ranges)
    if max(off[0] for _, off in missed) > SETTLE:
        turn, root, q, missed = _whole(skeleton, layers, local_q, turn, root, held, legs, ranges, angles)
    if problem := _problem(skeleton, missed):
        raise ValueError(problem)
    return turn, root, q


class _Limb:
    """A limb of `reach` set up on the local rotations `q` of a frame: its angles, their bounds and the frame's own."""

    def __init__(self, skeleton, q, leg, ranges):
        sk = self.sk = skeleton
        self.leg, self.arm, self.first = leg, isinstance(leg, Arm), leg.joints[0]
        self.carried = _carried(q, leg) if self.arm else None
        names = self.names = [(j, name) for j in leg.joints for name in sk.axes[sk.names[j]]]
        # an arm's own rotation with its blade's turn, as the pose writes it
        own = {j: qmul(self.carried, q[j]) if self.arm and j == self.first else q[j] for j in leg.joints}
        given = {j: decompose(sk.axes[sk.names[j]], own[j]) for j in leg.joints}
        self.authored = np.array([given[j].get(name, 0.0) for j, name in names])
        limit = [ranges.get(sk.names[j], {}).get(name, {}).get("limit", (-np.inf, np.inf)) for j, name in names]
        self.low, self.high = np.array([lo for lo, _ in limit], float), np.array([hi for _, hi in limit], float)
        if not self.arm:
            knee = [k for k, (j, name) in enumerate(names) if j == leg.joints[1]]
            self.bend, self.turn = (next(k for k in knee if names[k][1] == n) for n in ("flexion", "rotation"))
            # the knee bends to the foot, not back past the frame's own
            self.low[self.bend] = max(self.low[self.bend], min(0.0, self.authored[self.bend]))

    def bounds(self, theta):
        if self.arm:
            return self.low, self.high
        lo, hi = self.low.copy(), self.high.copy()
        share = min(1.0, max(0.0, theta[self.bend]) / KNEE_LOCK)
        lo[self.turn], hi[self.turn] = self.low[self.turn] * share, self.high[self.turn] * share
        return lo, hi

    def posed(self, q, theta):
        """`q` with the limb's joints at the angles `theta`."""
        sk, out = self.sk, q.copy()
        for j in self.leg.joints:
            out[j] = IDENTITY
            for (k, name), angle in zip(self.names, theta):
                if k == j and angle:
                    out[j] = qmul(out[j], quat(sk.axes[sk.names[j]][name], angle))
        if self.arm:
            out[self.first] = qmul(qconj(self.carried), out[self.first])
        return out

    def rows(self, layers, world, theta, extra=()):
        """Residuals and their derivatives by the limb's angles, then by the turns `extra` ([(axis, origin)])."""
        if self.arm:
            return _arm_rows(self.sk, layers, world, self.leg, self.names, theta, self.carried, extra)
        return _reach_rows(self.sk, layers, world, self.leg, self.names, theta, extra)

    def size(self):
        """How many residuals `rows` gives."""
        if self.arm:
            return 3 * len(self.leg.held) + 3 * len(self.leg.keep)
        return 6 + (3 if self.leg.keep is not None else 1)

    def eased(self, out):
        """`out` with the in-between joints of the limb at their shares, as `Motion._ease` gives them."""
        sk = self.sk
        for j in self.leg.joints:
            for k, helper in enumerate(sk.eases.get(j, ()), start=1):
                out[helper] = slerp(IDENTITY, out[j], k / (len(sk.eases[j]) + 1))
        return out


def _carried(q, limb):
    """Rotation of the shoulder girdle that an arm's own rotation takes back (identity for a leg)."""
    out = IDENTITY
    for joint in getattr(limb, "girdle", ()):
        out = qmul(out, q[joint])
    return out


def _steps(rows, theta, toward, bounds):
    """Steps from `theta` (degrees) towards the targets that `rows(theta)` gives (residuals, derivatives by radians),
    and the rest of the way `toward(theta)` (radians), within `bounds(theta)` (low, high in degrees): as `reach` takes
    them. The last `theta` and its residuals."""
    residual, jacobian = rows(theta)
    for _ in range(REACH_STEPS):
        lo, hi = bounds(theta)
        before, share = max(np.linalg.norm(residual), REACH_SLACK), 1.0
        for _ in range(REACH_HALVINGS):  # the whole step, else one towards a share of the targets and of the way
            step = _bounded_step(
                jacobian, share * residual, share * toward(theta), np.radians(lo - theta), np.radians(hi - theta)
            )
            if (longest := np.abs(step).max()) <= REACH_LONGEST:
                after = rows(theta + np.degrees(step))
                if np.linalg.norm(after[0]) <= before or longest < REACH_STILL:
                    break
            share /= 2
        else:
            break  # no step leaves the targets closer: they are as near as they come
        theta, (residual, jacobian) = theta + np.degrees(step), after
        if longest < REACH_STILL:
            break
    return theta, residual


def _reach(skeleton, layers, q, root, leg, ranges):
    limb = _Limb(skeleton, q, leg, ranges)

    def rows(theta):
        return limb.rows(layers, world_matrices(skeleton, limb.posed(q, theta), root), theta)

    def toward(theta):
        return np.radians(limb.authored - theta)

    theta, residual = _steps(rows, np.clip(limb.authored, *limb.bounds(limb.authored)), toward, limb.bounds)
    return limb.eased(limb.posed(q, theta)), _off(leg, residual), theta


def _whole(skeleton, layers, local_q, turn, root, held, legs, ranges, bent):
    """Turn, root translation, local rotations and misses (as `_bend` gives them) of a frame whose root and limbs
    are solved together (`settle`). Unknowns: a turn of the figure on top of `turn` (a rotation vector, its
    derivatives taken as at none) and a translation from `root`, both towards none, and the limbs' angles, towards
    the frame's own; steps as `reach` takes them, from the angles `bent` where the limbs alone ended, a metre of the
    translation counting as a radian. Holds that no limb reaches are met as well.

    The turn is about the root joint, or where the holds leave the figure a turn free (`_free_axis`: two hands
    pinned on a bar roll about it) about a point on its axis. That turn then moves nothing that the translation
    counts, so the figure keeps the placement's turn about it, which is the frame before's; turned about the root
    joint, it turned on every frame of a hold towards where the placement put the root with the frame's own limbs."""
    sk = skeleton
    limbs = [_Limb(sk, turned(local_q, turn), leg, ranges) for leg in legs]
    cuts = np.cumsum([0, 6, *(len(limb.authored) for limb in limbs)])
    own = {anchor.name for leg in legs for anchor, _ in leg.held}
    free = [(anchor, target) for anchor, target in held if anchor.name not in own]  # held by no limb that reaches
    below = [[sk.below(j) for j, _ in limb.names] for limb in limbs]
    eye = np.eye(3)
    world = world_matrices(sk, turned(local_q, turn), root)
    centre = _free_axis(sk, layers, world, legs, free)
    arm = None if centre is None else world[0, :3, 3] - centre  # from the centre to the root joint

    def angles(x):
        return [x[a:b] for a, b in zip(cuts[1:-1], cuts[2:])]

    def posed(x):
        rotation = np.radians(x[:3])
        size = np.linalg.norm(rotation)
        spin = quat(rotation / size, np.degrees(size)) if size else IDENTITY
        now = qmul(spin, turn) if size else turn
        q = turned(local_q, now)
        for limb, theta in zip(limbs, angles(x)):
            q = limb.posed(q, theta)
        there = root + np.radians(x[3:6])
        if size and centre is not None:  # turned about the centre, not the root joint
            there = there + qrotate(spin, arm) - arm
        return now, there, q

    def rows(x):
        _, there, q = posed(x)
        world = world_matrices(sk, q, there)
        pivot = world[0, :3, 3] if centre is None else centre + np.radians(x[3:6])
        spins = [(axis, pivot) for axis in eye]  # the root's turn about the root joint, or the centre
        out, columns = [], []
        for k, (limb, theta) in enumerate(zip(limbs, angles(x))):
            r, J = limb.rows(layers, world, theta, spins)
            block = np.zeros((len(r), cuts[-1]))
            block[:, cuts[k + 1] : cuts[k + 2]], block[:, :3] = J[:, : len(theta)], J[:, len(theta) :]
            for i, (_, target) in enumerate(limb.leg.held):  # held places move with the root's translation
                block[3 * i : 3 * i + 3, 3:6] = target.fixes
            out.append(r)
            columns.append(block)
        for anchor, target in free:
            p = anchor.at(sk, layers, world, target)
            block = np.zeros((3, cuts[-1]))
            block[:, :3] = np.stack([target.fixes @ np.cross(axis, p - pivot) for axis in eye], axis=1)
            block[:, 3:6] = target.fixes
            moving = (anchor.joint,) if anchor.joint is not None else anchor.region
            for k, (limb, theta) in enumerate(zip(limbs, angles(x))):
                turns = _turns(sk, world, limb.leg, limb.names, theta, limb.carried)
                for i, (axis, origin) in enumerate(turns):
                    if all(j in below[k][i] for j in moving):
                        block[:, cuts[k + 1] + i] = target.fixes @ np.cross(axis, p - origin)
            out.append(target.fixes @ (p - target.point))
            columns.append(block)
        return np.concatenate(out), np.concatenate(columns)

    def toward(x):
        rest = [limb.authored - theta for limb, theta in zip(limbs, angles(x))]
        return np.radians(np.concatenate([-x[:6], *rest]))

    def bounds(x):
        parts = [limb.bounds(theta) for limb, theta in zip(limbs, angles(x))]
        far = np.full(6, np.inf)
        return np.concatenate([-far, *(lo for lo, _ in parts)]), np.concatenate([far, *(hi for _, hi in parts)])

    x, residual = _steps(rows, np.concatenate([np.zeros(6), *bent]), toward, bounds)
    now, there, q = posed(x)
    missed, at = [], 0
    for limb in limbs:
        q = limb.eased(q)
        size = limb.size()
        missed.append((limb.leg, _off(limb.leg, residual[at : at + size])))
        at += size
    return now, there, q, missed


def _moves(skeleton, layers, world, legs, free):
    """How a small turn of the whole figure about the root joint and a translation (six columns) move every place of
    the limbs `legs` and of the holds `free` off its target and turn every direction a limb keeps, the limbs as they
    are in `world`; and the root joint."""
    pivot = world[0, :3, 3]
    blocks = []
    for anchor, target in [*(place for leg in legs for place in leg.held), *free]:
        p = anchor.at(skeleton, layers, world, target)
        p = p - target.fixes @ (p - target.point)  # on the target
        blocks.append(target.fixes @ np.hstack([-_skew(p - pivot), np.eye(3)]))  # how a turn and translation move it
    for leg in legs:
        plane = next((target.direction for _, target in leg.held if target.kind == "plane"), None)
        if isinstance(leg, Arm):
            kept = [direction for _, direction in leg.keep]
        elif plane is not None:  # a sole on a plane keeps lying in it
            blocks.append(np.append(np.cross(world[leg.joints[2], :3, :3] @ leg.across, plane), np.zeros(3))[None])
            kept = []
        else:
            kept = [leg.keep]
        blocks += [np.hstack([-_skew(direction), np.zeros((3, 3))]) for direction in kept]
    return np.vstack(blocks), pivot


def _free_axis(skeleton, layers, world, legs, free):
    """A point on the axis of a turn of the whole figure that keeps every place of the limbs `legs` and of the holds
    `free` on its target, and every direction a limb keeps, the limbs as they are in `world` (the line through two
    hands pinned on a bar, about which they roll): where every move that the holds leave free turns the figure. None
    where none is free or a translation is free too (a figure held on lines or planes alone)."""
    moves, pivot = _moves(skeleton, layers, world, legs, free)
    _, sizes, vt = np.linalg.svd(moves)
    free_moves = vt[int(np.sum(sizes > 1e-9 * sizes[0])) :]  # turns (about the root joint) and translations
    if not len(free_moves) or np.linalg.matrix_rank(free_moves[:, :3], tol=1e-6) < len(free_moves):
        return None
    # the point that no free move moves: w x (c - pivot) + v = 0 for each
    A = np.concatenate([_skew(move[:3]) for move in free_moves])
    return pivot + np.linalg.lstsq(A, -free_moves[:, 3:].reshape(-1), rcond=1e-9)[0]


UPRIGHT = 1.0  # degrees: an axis this near the plumb line is upright, and gravity turns a figure about it no way


def plumb_axis(skeleton, layers, world, legs, held):
    """(point, unit direction) of the one axis about which the holds `held` ([(anchor, target)]) and the limbs `legs`
    that reach leave the whole figure free to turn, the limbs as they are in `world`: the line through two hands on a
    bar, pinned on it or held on its line (along which they may slide as well), or on two rings. The direction has its
    largest component positive. A ValueError says where the holds leave no turn free, more than one, one about an
    upright axis, or the figure free to slide across the axis."""
    if not held:
        raise ValueError("plumb needs a hold: it turns the figure about the axis its holds leave free")
    own = {anchor.name for leg in legs for anchor, _ in leg.held}
    moves, pivot = _moves(skeleton, layers, world, legs, [(a, t) for a, t in held if a.name not in own])
    _, sizes, vt = np.linalg.svd(moves)
    free = vt[int(np.sum(sizes > 1e-9 * sizes[0])) :]  # turns (about the root joint) and translations
    _, turning, directions = np.linalg.svd(free[:, :3]) if len(free) else (None, np.zeros(0), None)
    if (rank := int(np.sum(turning > 1e-6))) != 1:
        raise ValueError(f"plumb: its holds leave {'more than one turn' if rank else 'no turn'} free")
    axis = directions[0] * np.sign(directions[0][np.argmax(np.abs(directions[0]))])
    if np.hypot(axis[0], axis[2]) < np.sin(np.radians(UPRIGHT)):
        raise ValueError("plumb: the turn its holds leave free is about an upright axis, which gravity does not turn")
    share = free[:, :3] @ axis  # each free move's turn about the axis
    turn = share @ free / (share @ share)  # the free move that turns once about the axis and slides as no other does
    for move, s in zip(free, share):
        slide = move[3:] - s * turn[3:]  # a translation the holds leave free
        if np.linalg.norm(slide - (slide @ axis) * axis) > 1e-6:
            raise ValueError("plumb: its holds leave the figure free to slide across the axis of its turn")
    # where w x (c - pivot) = -v for the turn w = axis and v its translation across it
    return pivot + np.cross(axis, turn[3:] - (turn[3:] @ axis) * axis), axis


def plumb(skeleton, layers, local_q, root, held, legs, angle=None, mass=None):
    """Local rotations, root translation and angle (radians) of a placed frame (`local_q` with the root's turn, `root`)
    turned as a whole about the axis its holds and limbs leave free (`plumb_axis`): by `angle` about the axis as
    `plumb_axis` directs it, or where that is None by the angle that puts the centre of mass (`mass`, a balance.Mass)
    in the upright plane through the axis: below the axis where it lies below it as placed, or level with it, and
    above where above. The turn keeps every held place on its target and every direction a limb keeps, so the limbs
    that reach stay as they are."""
    from . import balance  # it imports this module

    world = world_matrices(skeleton, local_q, root)
    point, axis = plumb_axis(skeleton, layers, world, legs, held)
    if angle is None:
        off = (mass or balance.Mass(skeleton)).centre(world) - point
        off -= (off @ axis) * axis
        up = np.array([0.0, 1.0, 0.0]) - axis[1] * axis
        up *= (1.0 if off @ up > 0 else -1.0) / np.linalg.norm(up)
        angle = float(np.arctan2(axis @ np.cross(off, up), off @ up))
    spin = quat(axis, np.degrees(angle))
    arm = world[0, :3, 3] - point  # from the axis to the root joint
    return turned(local_q, spin), root + qrotate(spin, arm) - arm, angle


def _skew(v):
    """The matrix S with S w = v x w."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _off(leg, residual):
    """(metres, anchor name, degrees): how far a limb's solve ends off its targets and off the turn it keeps, from its
    rows as `_reach_rows` and `_arm_rows` give them."""
    places = len(leg.held)
    worst, anchor = max(
        (float(np.linalg.norm(residual[3 * k : 3 * k + 3])), a.name) for k, (a, _) in enumerate(leg.held)
    )
    rest = residual[3 * places :]
    if len(rest) == 1:  # a sole held on a plane: how far its across direction leaves the plane
        degrees = np.degrees(np.arcsin(min(1.0, abs(rest[0]))))
    else:  # directions kept: the angle each chord stands for
        degrees = max(
            (np.degrees(2 * np.arcsin(min(1.0, np.linalg.norm(c) / 2))) for c in rest.reshape(-1, 3)), default=0
        )
    return worst, anchor, float(degrees)


def _turns(skeleton, world, leg, names, theta, carried=None):
    """Per angle of a limb: its axis in the world and the joint it turns about; an arm's first joint composes its
    angles in its parent's frame turned back by `carried`."""
    sk = skeleton
    turns = []
    for j in leg.joints:
        parent, done = world[sk.parents[j], :3, :3], IDENTITY
        if carried is not None and j == leg.joints[0]:
            parent = parent @ qmat(qconj(carried))
        for (k, name), angle in zip(names, theta):
            if k == j:
                axis = sk.axes[sk.names[j]][name]
                turns.append((parent @ qrotate(done, axis), world[j, :3, 3]))
                done = qmul(done, quat(axis, angle))
    return turns


def _cross(a, b):
    """Cross products of the rows of `a` with `b` (as np.cross, without its overhead for small arrays)."""
    a, b = np.asarray(a), np.asarray(b)
    return np.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def _reach_rows(skeleton, layers, world, leg, names, theta, extra=()):
    """Residuals of a leg's targets and flat sole, and their derivatives by its angles in radians, then by `extra`."""
    sk = skeleton
    turns = _turns(sk, world, leg, names, theta) + list(extra)
    axes, origins = np.array([w for w, _ in turns]), np.array([o for _, o in turns])
    rows, derivatives = [], []
    for anchor, target in leg.held:
        p = anchor.at(sk, layers, world, target)
        rows.append(target.fixes @ (p - target.point))
        derivatives.append(np.stack([target.fixes @ c for c in _cross(axes, p - origins)], axis=1))
    sole = world[leg.joints[2], :3, :3] @ leg.across
    plane = next((target.direction for _, target in leg.held if target.kind == "plane"), None)
    if plane is not None:
        rows.append([plane @ sole])
        derivatives.append(np.array([[plane @ c for c in _cross(axes, sole)]]))
    else:
        rows.append(sole - leg.keep)
        derivatives.append(_cross(axes, sole).T)
    return np.concatenate(rows), np.concatenate(derivatives)


def _arm_rows(skeleton, layers, world, arm, names, theta, carried, extra=()):
    """Residuals of an arm's held anchor and of the directions its hand keeps, and their derivatives by its angles,
    then by `extra`."""
    sk = skeleton
    turns = _turns(sk, world, arm, names, theta, carried) + list(extra)
    axes, origins = np.array([w for w, _ in turns]), np.array([o for _, o in turns])
    rows, derivatives = [], []
    for anchor, target in arm.held:
        p = anchor.at(sk, layers, world, target)
        rows.append(target.fixes @ (p - target.point))
        derivatives.append(np.stack([target.fixes @ c for c in _cross(axes, p - origins)], axis=1))
    hand = world[arm.joints[-1], :3, :3]
    for local, kept in arm.keep:
        now = hand @ local
        rows.append(now - kept)
        derivatives.append(_cross(axes, now).T)
    return np.concatenate(rows), np.concatenate(derivatives)


def _bounded_step(J, r, toward, low, high):
    """The step that meets J step = -r by least squares and goes the rest of the way `toward`, within low..high.

    An angle the step would take past a bound is set to it and the others step again.
    """
    free = np.ones(len(toward), bool)
    step = np.zeros(len(toward))
    while True:
        if free.any():
            rhs = -r - J[:, ~free] @ step[~free] - J[:, free] @ toward[free]
            step[free] = np.linalg.lstsq(J[:, free], rhs, rcond=1e-9)[0] + toward[free]
        out = free & ((step < low - 1e-12) | (step > high + 1e-12))
        if not out.any():
            return step
        step[out] = np.clip(step[out], low[out], high[out])
        free &= ~out
