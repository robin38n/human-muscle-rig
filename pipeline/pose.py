"""Poses and clips from rig/motion/: anatomical angles -> joint rotations -> skinned positions.

Quaternions are (x, y, z, w). The named rotations of a joint compose in the order joints.yaml lists
them, the first being the outermost. Motion files are JSON in the public form of schema/motion.schema.json,
or YAML in that form or in the short form of rig/motion/ (`public_form`); the pipeline works on the short form.
"""

import copy
import functools
import itertools
import json
import threading
from pathlib import Path

import jsonschema
import numpy as np
import yaml
from scipy import sparse
from scipy.spatial import cKDTree

from . import fit, props
from .paths import BODIES, BODY, RIG, ROOT, build_of

FPS = 30
IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])
SECTIONS = ("poses", "clips", "setups", "anchors")
MARKS = ("public", "step", "use")  # what a pose is in its own file: no pose takes them over from its `base`
NOT_ANGLES = ("lift", "hang", "setup", "hold", "reach", "plumb", *MARKS)  # entries of a pose that turn no joint
KEYWORDS = ("base", "setup", "hold", "lift", "hang", "reach", "plumb", "step", "use")  # in either form, not angles
SUFFIXES = (".yaml", ".yml", ".json")  # motion files
SCHEMA = ROOT / "schema" / "motion.schema.json"
DIGITS = 4  # decimals of the angles the pipeline works out for a resolved pose (hanging limbs)


def quat(axis, degrees):
    half = np.radians(degrees) / 2
    return np.append(np.asarray(axis, float) * np.sin(half), np.cos(half))


def qmul(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ax, ay, az, aw = (a[..., k] for k in range(4))
    bx, by, bz, bw = (b[..., k] for k in range(4))
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[..., 0] = aw * bx + ax * bw + ay * bz - az * by
    out[..., 1] = aw * by - ax * bz + ay * bw + az * bx
    out[..., 2] = aw * bz + ax * by - ay * bx + az * bw
    out[..., 3] = aw * bw - ax * bx - ay * by - az * bz
    return out


def ease(s):
    """The share of the way gone when the share `s` of the time is: slow at both ends."""
    return s * s * (3 - 2 * s)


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
    q = np.asarray(q, float)
    x, y, z, w = (q[..., k] for k in range(4))
    out = np.empty((*q.shape[:-1], 3, 3))
    out[..., 0, 0], out[..., 0, 1], out[..., 0, 2] = 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)
    out[..., 1, 0], out[..., 1, 1], out[..., 1, 2] = 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)
    out[..., 2, 0], out[..., 2, 1], out[..., 2, 2] = 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)
    return out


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
    """A pose with the entries of its `base` filled in, but its marks."""
    spec = poses[name]
    if "base" not in spec:
        return dict(spec)
    if spec["base"] not in poses:
        raise ValueError(f"pose {name}: base {spec['base']!r} does not exist")
    if spec["base"] in (name, *above):
        raise ValueError(f"pose {name}: its base leads back to itself")
    out = {key: value for key, value in based(poses, spec["base"], (name, *above)).items() if key not in MARKS}
    out.update({key: value for key, value in spec.items() if key != "base"})
    return out


def split(rule):
    """{joint: {rotation: degrees for a degree of the shoulder rhythm}} of the rule (drivers in joints.yaml)."""
    out = {}
    for target, part in rule["split"].items():
        joint, _, name = target.partition(".")
        out.setdefault(joint, {})[name] = part
    return out


def brought(skeleton):
    """[(joint, rotation, joint, rotation, share)]: rotations of driven joints that another of the same side brings with
    it (`with` under `drivers` in joints.yaml), so many degrees for each of its degrees."""
    out = []
    for target, sources in (skeleton.config or {}).get("drivers", {}).get("with", {}).items():
        joint, _, name = target.partition(".")
        for source, share in sources.items():
            other, _, by = source.partition(".")
            out += [(joint + side, name, other + side, by, share) for side in ("_r", "_l")]
    return out


@functools.lru_cache(maxsize=8)
def _brought(own):
    """`brought` of a skeleton, asked for in every pose."""
    return brought(own.it)


def girdle(skeleton, rule, side):
    """Indices of the joints between the trunk and an upper arm, from the trunk outwards: from the first on that the
    shoulder rhythm turns."""
    turned, chain = {skeleton.index(joint + side) for joint in split(rule)}, []
    joint = skeleton.parents[skeleton.index(rule["arm"] + side)]
    while turned:
        chain.append(joint)
        turned.discard(joint)
        joint = skeleton.parents[joint]
    return chain[::-1]


def rhythm(rule, bone, direction):
    """Degrees by which the shoulder rhythm (`rule`, drivers in joints.yaml) turns the blade up under an arm that points
    along `bone` in the rest pose and along `direction` (..., 3) now; below 0 it turns down, for an arm behind."""

    def share(degrees):
        return np.clip((degrees - rule["from"]) * rule["share"], 0, rule["limit"])

    lifted = np.degrees(np.arccos(np.clip(direction @ bone, -1, 1)))
    behind = np.degrees(np.arcsin(np.clip(-direction[..., 2], 0, 1)))  # behind the plane of the shoulders
    return share(lifted) - 2 * share(behind)  # once to cancel the lift, once to turn the blade down


def _child(skeleton, joint):
    """First child of a joint that is not an in-between joint."""
    helpers = {h for between in skeleton.eases.values() for h in between}
    return next(j for j, p in enumerate(skeleton.parents) if p == joint and j not in helpers)


@functools.lru_cache(maxsize=8)
def _shoulders(own):
    """What the shoulder rhythm turns on a skeleton, per side: [(its rule, the arm, the direction of its bone at rest,
    [(joint of the girdle, its name, degrees of each rotation for a degree)], the joints between trunk and arm)]."""
    sk, out = own.it, []
    rule = sk.config.get("drivers", {}).get("shoulder_rhythm")
    for side in ("_r", "_l") if rule else ():
        arm = sk.index(rule["arm"] + side)
        bone = sk.positions[_child(sk, arm)] - sk.positions[arm]
        bone /= np.linalg.norm(bone)
        turned = [(sk.index(joint + side), joint + side, parts) for joint, parts in split(rule).items()]
        out.append((rule, arm, bone, turned, girdle(sk, rule, side)))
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
        out = {key: spec[key] for key in (*MARKS, "setup", "hold", "reach", "lift", "plumb") if key in spec}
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
                    if name not in sk.axes[joint] or joint in sk.driven:
                        raise ValueError(f"{label}: {joint} has no rotation {name!r}")
                    angles.setdefault(joint, {})
                    angles[joint][name] = angles[joint].get(name, 0.0) + float(v)
        return angles

    def _compose(self, joint, angles):
        """The rotation (x, y, z, w) that a joint's named angles give."""
        q = fit.IDENTITY
        for name, axis in self.skeleton.axes[joint].items():
            if angles.get(name):
                q = fit.multiply(q, quat(axis, angles[name]).tolist())
        return q

    def _shoulder_rhythm(self, angles, q):
        """Turn the shoulder girdle with a raised arm: up, or down for an arm behind the trunk.

        The arm keeps the direction it was given, whatever the joints between it and the trunk do.
        """
        for rule, arm, bone, turned, between in _shoulders(Own(self.skeleton)):
            turn = float(rhythm(rule, bone, qrotate(q[arm], bone)))
            for joint, name_of, parts in turned:
                driven = dict(angles.get(name_of, {}))
                for name, part in parts.items():
                    driven[name] = driven.get(name, 0.0) + turn * part
                q[joint] = self._compose(name_of, driven)
            carried = IDENTITY
            for joint in between:
                carried = qmul(carried, q[joint])
            q[arm] = qmul(qconj(carried), q[arm])

    def _follow(self, q):
        """Turn the joints that only follow another one: by the shortest way to the point they keep pointing at."""
        sk = self.skeleton
        for joint, (leader, point) in sk.follows.items():
            moved, above = point, leader
            while above != sk.parents[joint]:
                if above < 0:
                    raise ValueError(f"{sk.names[joint]} can only follow a joint below its own parent")
                moved = qrotate(q[above], moved - sk.positions[above]) + sk.positions[above]
                above = sk.parents[above]
            q[joint] = arc(point - sk.positions[joint], moved - sk.positions[joint])

    def _hang(self, q, joints):
        """Let limbs hang: straight down from their joint, swung out just far enough to clear the body.

        The rotations the pose gives such a joint apply on top (a twist, for instance).
        """
        sk = self.skeleton
        down = np.array([0.0, -1.0, 0.0])
        world = world_matrices(sk, q)
        limbs = [j for joint in joints for j in (joint, int(sk.mirror[joint]))]
        blocked = self.body.obstacle(eased(sk, q.copy()), limbs) if self.body else None
        for joint in joints:
            twin = int(sk.mirror[joint])
            bone = sk.positions[_child(sk, joint)] - sk.positions[joint]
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
                return self.body.touches(eased(sk, trial), joint, blocked)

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
        return self.driven(angles, q)

    def driven(self, angles, q):
        """The rotations `q` that the named `angles` give, with those of the joints that other joints drive."""
        angles = {joint: dict(rotations) for joint, rotations in angles.items()}
        for joint, name, other, by, share in _brought(Own(self.skeleton)):
            own = angles.setdefault(joint, {})
            own[name] = own.get(name, 0.0) + share * angles.get(other, {}).get(by, 0.0)
            q[self.skeleton.index(joint)] = self._compose(joint, own)
        self._shoulder_rhythm(angles, q)
        self._follow(q)
        return eased(self.skeleton, q)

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
            u = ease(s)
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

    def __init__(self, m, step=3, probes=1500):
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
        below = self._limb(joint) - {joint, *self.skeleton.helpers(joint)}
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
    plain = tuple(tuple(map(float, axis)) for axis in axes.values())
    names, theta = list(axes), _decomposed(plain, tuple(map(float, q)))
    return dict(zip(names[len(names) - len(theta) :], theta))  # a rotation left out stays 0


ROUNDED = 1e-6  # of a unit quaternion: solutions this alike differ by the seven decimals that files give a rotation


@functools.lru_cache(maxsize=4096)  # a limb that reaches is read anew where it is solved together with the root
def _decomposed(axes, q):
    size, found = fit.norm(q), []
    q = tuple(v / size for v in q)
    for used in [axes[1:], axes] if len(axes) > 3 else [axes]:
        for seed in itertools.product((0.0, -90.0, 90.0), repeat=len(used)):
            theta = [(angle + 180.0) % 360.0 - 180.0 for angle in fit.angles(used, q, seed)]
            error = fit.norm(fit.off(used, q, theta))
            if error < ROUNDED:
                return theta
            found.append((error, theta))
    least = min(error for error, _ in found)
    return next(theta for error, theta in found if error < least + ROUNDED)  # the first: from nearest to the rest pose


class Own:
    """An object as the key of a cache: itself, whatever it holds."""

    def __init__(self, it):
        self.it = it

    def __hash__(self):
        return id(self.it)

    def __eq__(self, other):
        return self.it is other.it


@functools.lru_cache(maxsize=8)
def _tree(own):
    """Of a skeleton: the offsets of its joints, the joints by how far they hang from the root, those of each step with
    their parents, and the inverse bind matrices."""
    skeleton = own.it
    depth = []
    for parent in skeleton.parents:  # parents come before their children
        depth.append(0 if parent < 0 else depth[parent] + 1)
    steps = [np.flatnonzero(np.array(depth) == d) for d in range(1, max(depth) + 1)]
    inverse_bind = np.tile(np.eye(4), (len(skeleton.names), 1, 1))
    inverse_bind[:, :3, 3] = -skeleton.positions
    return skeleton.offsets, [(js, np.array(skeleton.parents)[js]) for js in steps], inverse_bind


def world_matrices(skeleton, local_q, root_translation=(0.0, 0.0, 0.0)):
    """Joint world matrices (..., J, 4, 4) for local rotations (..., J, 4) and the root translations (..., 3) that go
    with them; joints keep their rest offsets."""
    offsets, steps, _ = _tree(Own(skeleton))
    R = qmat(local_q)
    local = np.zeros((*R.shape[:-2], 4, 4))
    local[..., :3, :3], local[..., :3, 3], local[..., 3, 3] = R, offsets, 1.0
    local[..., 0, :3, 3] = offsets[0] + np.asarray(root_translation)
    world = local.copy()
    for joints, parents in steps:
        world[..., joints, :, :] = world[..., parents, :, :] @ local[..., joints, :, :]
    return world


@functools.lru_cache(maxsize=64)
def _below(own, joint):
    """Of the joints from `joint` down: all in the order of their steps, and per step where it lies among them, its
    joints and their parents."""
    below = own.it.below(joint)
    steps = [(np.array([joint]), np.array([own.it.parents[joint]]))]
    steps += [(js[np.isin(ps, below)], ps[np.isin(ps, below)]) for js, ps in _tree(own)[1]]
    steps = [(js, ps) for js, ps in steps if len(js)]
    ends = np.cumsum([0, *(len(js) for js, _ in steps)])
    return np.concatenate([js for js, _ in steps]), [(slice(a, b), *s) for a, b, s in zip(ends, ends[1:], steps)]


def moved(skeleton, world, local_q, joint):
    """`world_matrices` of the local rotations (J, 4), from those of a pose that differs only at `joint` and below."""
    own = Own(skeleton)
    joints, steps = _below(own, joint)
    local = np.zeros((len(joints), 4, 4))
    local[:, :3, :3], local[:, :3, 3], local[:, 3, 3] = qmat(local_q[joints]), _tree(own)[0][joints], 1.0
    world = world.copy()
    for at, js, parents in steps:
        world[js] = world[parents] @ local[at]
    return world


def skin_matrices(skeleton, world):
    """World matrix times inverse bind matrix for every joint."""
    return world @ _tree(Own(skeleton))[2]


SKINNED = 10_000  # vertices skinned at once: what they gather of the matrices stays in the cache


def skin(V, joints, weights, matrices):
    """Linear blend skinning: positions (n, 3) with (n, k) joint indices and weights."""
    out, rows = np.zeros((len(V), 3)), matrices[:, :3]
    for start in range(0, len(V), SKINNED):
        some = slice(start, start + SKINNED)
        homogeneous = np.concatenate([V[some], np.ones((len(V[some]), 1))], axis=1)
        for k in range(joints.shape[1]):
            out[some] += weights[some, k : k + 1] * np.einsum("nij,nj->ni", rows[joints[some, k]], homogeneous)
    return out


BLOCK = 8  # frames posed in one product: enough to share its cost, few enough to stay in the cache


class Skinned:
    """Vertices that move with joints of a skeleton (`joints` and `weights`, (n, k) each), set up to be posed in many
    frames: as one sparse product (`blend`), their weighted rest positions times the stacked skin matrices."""

    def __init__(self, skeleton, V, joints, weights):
        self.V, self.joints, self.weights = V.astype(np.float64), joints, weights.astype(np.float64)
        n, k = joints.shape
        homogeneous = np.concatenate([self.V, np.ones((n, 1))], axis=1)
        columns = joints[:, :, None].astype(np.int64) * 4 + np.arange(4)
        values = self.weights[:, :, None] * homogeneous[:, None, :]
        shape = (n, 4 * len(skeleton.names))
        self.blend = sparse.csr_matrix((values.ravel(), columns.ravel(), np.arange(n + 1) * 4 * k), shape=shape)
        self.blend.eliminate_zeros()

    def posed(self, matrices):
        """Positions (n, 3) for skin matrices (J, 4, 4)."""
        return next(self.each(matrices[None]))

    def each(self, stack):
        """Positions (n, 3) in each frame of skin matrices (F, J, 4, 4), one after the other."""
        for k in range(0, len(stack), BLOCK):
            block = stack[k : k + BLOCK]
            P = self.blend @ block[:, :, :3].transpose(1, 3, 0, 2).reshape(-1, 3 * len(block))
            for f in range(len(block)):
                yield P[:, 3 * f : 3 * f + 3]

    def skinned(self, some, matrices):
        """Positions of some of the vertices for skin matrices (J, 4, 4), each summed by itself (`skin`)."""
        return skin(self.V[some], self.joints[some], self.weights[some], matrices)

    def along(self, matrices, direction):
        """How far (n,) each vertex reaches along `direction` for skin matrices (J, 4, 4)."""
        return self.blend @ (np.asarray(direction, float) @ matrices[:, :3]).ravel()

    def lowest(self, matrices, direction):
        """Position of the vertex that reaches least far along `direction`, the first of those that do."""
        reach = self.along(matrices, direction)
        P = self.skinned(np.flatnonzero(reach <= reach.min() + 1e-9), matrices)
        return P[np.argmin(P @ direction)]


class Surface(Skinned):
    """Every vertex of a model, its layers in their order: a sample of every third saw 3 mm of a muscle that stood 9 mm
    into a wall."""

    def __init__(self, m):
        layers = list(m.layers.values())
        V, joints, weights = (np.concatenate([getattr(la, a) for la in layers]) for a in ("V", "joints", "weights"))
        super().__init__(m.skeleton, V, joints, weights)
        self.cell = np.concatenate([la.cell for la in layers])
        starts = np.cumsum([0] + [len(la.V) for la in layers[:-1]])
        # column by column, as the faces are read; the same in every frame, which who looks at many can go by (gpu.py)
        self.faces = np.asfortranarray(np.concatenate([la.F.astype(np.int64) + s for la, s in zip(layers, starts)]))
        self.faces.flags.writeable = False
        self._bound = {}
        self._lock = threading.Lock()

    def __getstate__(self):  # for a worker process: a lock stays where it is
        return {name: value for name, value in vars(self).items() if name != "_lock"}

    def __setstate__(self, state):
        vars(self).update(state, _lock=threading.Lock())

    def bound(self, joints):
        """Which vertices follow the joints (a tuple) with more than half their weight: an anchor's region, worked
        out once for every frame that holds it."""
        with self._lock:
            found = self._bound.get(joints)
        if found is None:
            found = (self.weights * np.isin(self.joints, joints)).sum(axis=1) > 0.5
            with self._lock:
                self._bound[joints] = found
        return found


def floor_offset(skeleton, layers, local_q, lift=0.0, step=3):
    """Root translation that rests the lowest point of the posed figure `lift` metres above the floor."""
    matrices = skin_matrices(skeleton, world_matrices(skeleton, local_q))
    low = _sampled(Own(skeleton), Own(layers), step).lowest(matrices, np.array([0.0, 1.0, 0.0]))[1]
    return np.array([0.0, lift - low, 0.0])


@functools.lru_cache(maxsize=4)
def _sampled(skeleton, layers, step):
    """Every `step`-th vertex of a model's layers."""
    parts = ([getattr(la, a)[::step] for la in layers.it.values()] for a in ("V", "joints", "weights"))
    return Skinned(skeleton.it, *map(np.concatenate, parts))


MET = 1e-6  # metres: holds a translation meets this closely leave the figure as it is turned
TURNS = 50  # Gauss-Newton steps at most; ends sooner on a step under 1e-12 radians or no closer to the holds


def eased(skeleton, q, joints=None):
    """`q` with the in-between joints of `joints` (of all, without them) at equal shares of their joint's rotation, and
    with the joints that ride on a bone turned back to the orientation they keep."""
    (of, helpers, shares), riders = _helpers(Own(skeleton))
    if joints is not None:
        own = np.isin(of, list(joints))
        of, helpers, shares = of[own], helpers[own], shares[own]
    q[helpers] = slerp(IDENTITY, q[of], shares[:, None])
    turns = q.tolist()  # and one by one in plain numbers: for four of them NumPy takes longer to begin than to work
    for rider, way in riders:
        out = fit.IDENTITY
        for joint, back in way:
            x, y, z, w = turns[joint]
            out = fit.multiply(out, (-x, -y, -z, w) if back else (x, y, z, w))
        q[rider] = turns[rider] = out
    return q


@functools.lru_cache(maxsize=8)
def _helpers(own):
    """Of a skeleton: its in-between joints, as (the joint each has a share of, itself, the share), and its riders, each
    with the way from the bone it rides on to the joint it keeps the orientation of (`_way`)."""
    skeleton = own.it
    shared = [
        (joint, helper, step / (len(between) + 1))
        for joint, between in skeleton.eases.items()
        for step, helper in enumerate(between, start=1)
    ]
    of, helpers, shares = np.array(shared, float).reshape(-1, 3).T
    riders = [(rider, _way(skeleton.parents, skeleton.parents[rider], kept)) for rider, kept in skeleton.keeps.items()]
    return (of.astype(int), helpers.astype(int), shares), riders


def _way(parents, a, b):
    """The joints whose local rotations, multiplied in this order, lead from the axes of joint `a` to those of joint
    `b`: [(joint, whether it is turned back)]."""
    ups, downs = [], []  # parents come before their children: the later of the two hangs lower
    while a != b:
        if a > b:
            ups.append((a, True))
            a = parents[a]
        else:
            downs.append((b, False))
            b = parents[b]
    return ups + downs[::-1]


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
    c = balance.segments(skeleton).centre(world)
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
