import functools
import json
import pickle
from pathlib import Path

import jsonschema
import yaml

from . import tables
from .paths import BODIES, BODY, RIG, ROOT, build_of

SECTIONS = ("poses", "clips", "setups", "anchors")
MARKS = ("public", "step", "use")
NOT_ANGLES = ("lift", "hang", "setup", "hold", "reach", "plumb", *MARKS)
KEYWORDS = ("base", "setup", "hold", "lift", "hang", "reach", "plumb", "step", "use")
SUFFIXES = (".yaml", ".yml", ".json")
SCHEMA = ROOT / "schema" / "motion.schema.json"


@functools.cache
def _validator():
    return jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))


def check(data, where):
    error = jsonschema.exceptions.best_match(_validator().iter_errors(data))
    if error is not None:
        at = "/".join(str(part) for part in error.absolute_path)
        raise ValueError(f"{where}: {at + ': ' if at else ''}{error.message}")


def examples(body=BODY):
    return RIG / "motion" if body == BODIES[0] else build_of(body) / "motion.json"


def _again(names):
    return next((k for k, name in enumerate(names) if name in names[:k]), None)


def _object(pairs):
    if (k := _again([name for name, _ in pairs])) is not None:
        raise ValueError(f"{pairs[k][0]!r} is given twice")
    return dict(pairs)


class _Yaml(tables.LOADER):
    def construct_mapping(self, node, deep=False):
        if (k := _again([key.value for key, _ in node.value])) is not None:
            key = node.value[k][0]
            raise yaml.MarkedYAMLError(problem=f"{key.value!r} is given twice", problem_mark=key.start_mark)
        return super().construct_mapping(node, deep)


@tables.once
def _packed(file):
    with open(file, encoding="utf-8") as f:
        data = json.load(f, object_pairs_hook=_object) if file.suffix == ".json" else _unwritten_as_empty(f)
    return pickle.dumps(data)


def _unwritten_as_empty(file):
    data = yaml.load(file, _Yaml)
    data = {} if data is None else data
    for section in SECTIONS if isinstance(data, dict) else ():
        if section in data and data[section] is None:
            data[section] = {}
        elif isinstance(data.get(section), dict):
            data[section] = {name: {} if entry is None else entry for name, entry in data[section].items()}
    return data


def read(file, strict=False):
    file = Path(file)
    try:
        data = pickle.loads(_packed(file))
    except (yaml.YAMLError, ValueError) as problem:
        raise ValueError(f"{file.name}: {problem}") from None
    if strict:
        check(data if file.suffix == ".json" else public_form(data), file.name)
    elif not isinstance(data, dict):
        raise ValueError(f"{file.name}: not an object with {', '.join(SECTIONS)}")
    elif unknown := set(data) - {*SECTIONS, "$schema", "body"}:
        raise ValueError(f"{file.name}: unknown section {sorted(unknown)[0]!r}")
    elif odd := [section for section in SECTIONS if not isinstance(data.get(section, {}), dict)]:
        raise ValueError(f"{file.name}: {odd[0]} is not an object of names")
    return short_form(data)


def load(path, strict=False):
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
    if not isinstance(data, dict):
        return data
    out = dict(data)
    for section, change in (("poses", pose), ("clips", clip)):
        if isinstance(data.get(section), dict):
            out[section] = {n: change(n, e) if isinstance(e, dict) else e for n, e in data[section].items()}
    return out


def _joined(pose, joint, given, more):
    if not isinstance(given, dict) or not isinstance(more, dict):
        return more
    if twice := sorted(set(given) & set(more)):
        raise ValueError(f"pose {pose}: {joint}.{twice[0]} is given twice")
    return {**given, **more}


def _hold(hold, target):
    return {anchor: target(t) for anchor, t in hold.items()} if isinstance(hold, dict) else hold


def public_form(data):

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
                    section = out.setdefault(entry, {})
                    section[joint] = _joined(name, joint, section.get(joint, {}), rotations)
            elif entry in KEYWORDS or not isinstance(value, dict):
                out[entry] = value
            else:
                for rotation, v in value.items():
                    section = out.setdefault("chains" if isinstance(v, list) else "angles", {})
                    section[entry] = _joined(name, entry, section.get(entry, {}), {rotation: v})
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

    def target(written):
        return "pin" if written == {"pin": True} else written

    def pose(name, spec):
        out = {}
        for entry, value in spec.items():
            if entry in ("angles", "chains") and isinstance(value, dict):
                for joint, rotations in value.items():
                    out[joint] = _joined(name, joint, out.get(joint, {}), rotations)
            elif entry in KEYWORDS:
                out[entry] = _hold(value, target) if entry == "hold" else value
            else:
                out[entry] = _joined(name, entry, out.get(entry, {}), value)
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
