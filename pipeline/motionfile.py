"""Motion files: poses, clips, setups and places as JSON in the public form of schema/motion.schema.json, or as YAML in
that form or in the short form of rig/motion/ (`public_form`). The pipeline works on the short form.
"""

import functools
import json
from pathlib import Path

import jsonschema
import yaml

from .paths import BODIES, BODY, RIG, ROOT, build_of

SECTIONS = ("poses", "clips", "setups", "anchors")
MARKS = ("public", "step", "use")  # what a pose is in its own file: no pose takes them over from its `base`
NOT_ANGLES = ("lift", "hang", "setup", "hold", "reach", "plumb", *MARKS)  # entries of a pose that turn no joint
KEYWORDS = ("base", "setup", "hold", "lift", "hang", "reach", "plumb", "step", "use")  # in either form, not angles
SUFFIXES = (".yaml", ".yml", ".json")  # motion files
SCHEMA = ROOT / "schema" / "motion.schema.json"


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
    already: `public_form` undone, `public` kept. Every key comes as [time, pose, options], {} for none."""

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
            written = [written.get("time"), written.get("pose"), options]
        if isinstance(written, list) and len(written) == 2:
            written = [*written, {}]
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
