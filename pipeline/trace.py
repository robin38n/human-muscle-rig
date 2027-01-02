import ast
import atexit
import builtins
import functools
import hashlib
import itertools
import json
import os
import stat
import sys
import threading
import tomllib
from importlib.machinery import PathFinder
from pathlib import Path

from . import cost, rust

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
FORMAT = 3
WHOLE, LEVEL, TOP = "*", "=", "<module>"
QUIET = {"cache", "cached_property", "contextmanager", "dataclass", "lru_cache", "once"}
UNRECORDED = {f"{PACKAGE.name}/{name}.py" for name in ("cost", "rust", "timing")}
HIDES = {*dir(builtins)}
ANY = {"eval", "exec", "globals"}
_FUNCTION = 1
_EVENTS = sys.monitoring.events.PY_START | sys.monitoring.events.PY_RESUME
_TOOL = sys.monitoring.PROFILER_ID
_live = _bare = ()
_own = threading.local()
_before = None
_beginning = threading.Lock()
_began = None
_stat = os.stat
_follows = {}
_imports = {}
_parsed = {}
KNOWN = Path(".cache") / "pieces"
VERSIONS = 8
_known = {}
_knowing = threading.Lock()
_taking = threading.Lock()
_hashed = {}
_numbers = itertools.count()


def _hash(*parts):
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part if isinstance(part, bytes) else str(part).encode())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


class _Split(ast.NodeTransformer):
    def __init__(self):
        self.path, self.functions, self.classes = [], {}, set()

    def visit_FunctionDef(self, node):
        self.functions.setdefault(".".join([*self.path, node.name]), []).append(node)
        a = node.args
        every = [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]
        computed = [
            *node.decorator_list,
            *a.defaults,
            *a.kw_defaults,
            node.returns,
            *(x and x.annotation for x in every),
        ]
        left = [ast.Constant(node.name), *(e for e in computed if e is not None and not isinstance(e, ast.Constant))]
        return ast.Expr(ast.Tuple(left, ast.Load()))

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.path.append(node.name)
        self.classes.add(".".join(self.path))
        self.generic_visit(node)
        self.path.pop()
        return node


def _given(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name: node}
    if isinstance(node, ast.Import):
        return {(a.asname or a.name).split(".")[0]: ast.Import([a]) for a in node.names}
    if isinstance(node, ast.ImportFrom):
        return {a.asname or a.name: ast.ImportFrom(node.module, [a], node.level) for a in node.names}
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        targets = [*targets, *(x.target for x in ast.walk(node) if isinstance(x, ast.NamedExpr))]
        found = [x for t in targets for x in ast.walk(t)]
        if all(isinstance(x, (ast.Name, ast.Tuple, ast.List, ast.Starred, ast.expr_context)) for x in found):
            return {x.id: node for x in found if isinstance(x, ast.Name)}
    return None


def _imported(node, file):
    out, package = {}, PACKAGE.name
    for x in ast.walk(node):
        if isinstance(x, ast.ImportFrom):
            folder = file.split("/")[:-1]
            at = [*(folder[: len(folder) + 1 - x.level] if x.level else ()), *(x.module or "").split(".")]
            if at[0] == package:
                out |= {a.asname or a.name: ("/".join(filter(None, at)), a.name) for a in x.names}
        elif isinstance(x, ast.Import):
            for path, name in ((a.name.split("."), a.asname) for a in x.names):
                if path[0] == package:
                    out[name or package] = ("/".join(path[:-1]), path[-1]) if name else ("", package)
    return out


def _loaded(code, inside=None):
    out = {}
    for c in code.co_consts:
        if isinstance(c, type(code)):
            function = inside or (c.co_qualname if c.co_flags & _FUNCTION else None)
            for name, names in [(function, c.co_names), *_loaded(c, function).items()]:
                out.setdefault(name, set()).update(names)
    return out


def _mentions(nodes, file, given, imported, loaded=None):
    out = set()
    if loaded is not None:
        given, imported = given & loaded, {name: at for name, at in imported.items() if name in loaded}
    for node in nodes:
        known, said = imported | _imported(node, file), set()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out |= {f"{at}:{name}?" for at, name in _imported(node, file).values()}
            continue
        for x in ast.walk(node):
            if id(x) in said:
                continue
            path, root = [], x
            while isinstance(root, ast.Attribute):
                path, root = [root.attr, *path], root.value
                said.add(id(root))
            if isinstance(root, ast.Name):
                out |= {root.id} & given | ({LEVEL} if root.id in ANY - given else set())
                if root.id in known:
                    at, name = known[root.id]
                    out.add(f"{at}:{'.'.join([name, *path])}")
            elif isinstance(x, ast.AnnAssign):
                said.add(id(x.target))
    return sorted(out)


def pieces(source, file):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            first = node.body[0] if node.body else None
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                del node.body[0]
    whole, split, names, does = _hash(ast.dump(tree)), _Split(), {}, []
    imported = {}
    for k, node in enumerate(tree.body):
        if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'":
            continue
        given, wraps = _given(node), getattr(node, "decorator_list", ())
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            imported |= _imported(node, file)
        called = [d.func if isinstance(d, ast.Call) else d for d in wraps]
        quiet = all(getattr(d, "attr", getattr(d, "id", None)) in QUIET for d in called)
        left = tree.body[k] = split.visit(node)
        if given is None or not quiet or given.keys() & HIDES:
            does.append(left)
        for name, what in (given or {}).items():
            names.setdefault(name, []).append(left if what is node else what)
    given = {*names, *split.functions}
    plain = {n for n, by in names.items() if all(isinstance(x, ast.Expr) and len(x.value.elts) == 1 for x in by)}
    parts = split.functions | {f"{name}=": by for name, by in names.items() if name not in plain} | {TOP: does}
    found = {WHOLE: whole, LEVEL: _hash(ast.dump(tree))} | {p: _hash(*map(ast.dump, by)) for p, by in parts.items()}
    loaded = _loaded(compile(source, file, "exec")) | {None: None}
    mentions = {p: _mentions(by, file, given, imported, loaded.get(p)) for p, by in parts.items()}
    return found, split.classes, mentions


def piece_of(qualname, known, classes):
    name = qualname.split(".<locals>", 1)[0]
    if name in known:
        return name
    inside, _, last = name.rpartition(".")
    if name in classes or last.startswith("<") and (not inside or inside in classes):
        own = f"{name.split('.')[0]}="
        return own if own in known else LEVEL
    return WHOLE


_SPLITTER = _hash(Path(__file__).read_bytes(), sys.version)


def _split(file, source):
    of_file = file.removesuffix(".py").replace("/", "-")
    made = ROOT / KNOWN / f"{of_file}-{_hash(_SPLITTER, file, source)}.json"
    with _knowing:
        if made not in _known:
            try:
                _known[made] = json.loads(made.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                with cost.spending():
                    found, classes, mentions = pieces(source, file)
                    _known[made] = found, sorted(classes), mentions
                    _hand_on(made, of_file)
        found, classes, mentions = _known[made]
    return found, set(classes), mentions


def _hand_on(made, of_file):
    tmp = made.with_name(f".tmp.{os.getpid()}.{made.name}")
    try:
        try:
            made.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(_known[made]), encoding="utf-8")
            os.replace(tmp, made)
            versions = sorted(made.parent.glob(f"{of_file}-{'?' * 16}.json"), key=os.path.getmtime)
            for old in versions[:-VERSIONS]:
                old.unlink(missing_ok=True)
        finally:
            tmp.unlink(missing_ok=True)
    except OSError:
        pass


def _pieces(file):
    path = ROOT / file
    at = _stat(path)
    found = _parsed.get(file)
    if not found or found[0] != (at.st_mtime_ns, at.st_size):
        found = _parsed[file] = ((at.st_mtime_ns, at.st_size), _split(file, path.read_text(encoding="utf-8")))
        _follows.clear()
    return found[1]


def _module(at):
    return next((f for f in (f"{at}.py", f"{at}/__init__.py") if (ROOT / f).is_file()), None)


def _asked_of(at, path):
    names = path.split(".")
    while names and _module(below := f"{at}/{names[0]}".lstrip("/")):
        at, names = below, names[1:]
    if (there := _module(at)) is None or not names:
        return [(there, None)] if there else []
    found = [(there, names[0])]
    for said in _pieces(there)[2].get(f"{names[0]}=", ()):
        if said.endswith("?"):
            its, _, given = said[:-1].partition(":")
            found += _asked_of(its, ".".join([given, *names[1:]]))
    return found


def _at_import(file):
    name = file.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
    return _imports.get(name) if name in sys.modules else {"code": {}, "files": {}, "folders": ()}


def _asks(file, piece, importing):
    if (known := _follows.get((file, piece, importing))) is not None:
        return known
    pieces, _, mentions = _pieces(file)
    asked = set()
    if piece in (WHOLE, LEVEL):
        for part in mentions:
            if (given := part == TOP or part.endswith("=")) or piece == WHOLE:
                asked |= _asks(file, part, importing or given)
    if f"{(own := piece.split('.')[0])}=" in pieces:
        asked.add((file, f"{own}=", True))
    for said in mentions.get(piece, ()):
        at, elsewhere, path = said.partition(":")
        for there, name in _asked_of(at, path.rstrip("?")) if elsewhere else [(file, said)]:
            if name is None or name == LEVEL:
                asked |= set() if path.endswith("?") else {(there, LEVEL, True)}
                continue
            theirs = _pieces(there)[0]
            asked |= {(there, p, True) for p in (TOP, f"{name}=") if p in theirs and (elsewhere or p != TOP)}
            if importing and not _at_import(file):
                asked |= {(there, p, True) for p in theirs if p == name or p.startswith(f"{name}.")}
    _follows[file, piece, importing] = asked
    return asked


def _reached(code):
    todo = [(file, p, p == TOP or p.endswith("=")) for file, ran in code.items() for p in {*ran, TOP}]
    done, imported = set(), set()
    while todo:
        if (one := todo.pop()) in done:
            continue
        done.add(one)
        todo += _asks(*one)
        if one[2] and one[0] not in imported and (seen := _at_import(one[0])):
            imported.add(one[0])
            for file, ran in seen["code"].items():
                todo += [(file, piece_of(n, *_pieces(file)[:2]), False) for n in ran if n != TOP]
    out = {}
    for file, piece, _ in done:
        if file not in UNRECORDED:
            out.setdefault(file, set()).add(piece)
    return {file: {WHOLE} if WHOLE in found else found for file, found in out.items()}


def lock():
    at = _stat(ROOT / "uv.lock")
    found = _hashed.get("uv.lock#pins")
    if not found or found[0] != (at.st_mtime_ns, at.st_size):
        found = _hashed["uv.lock#pins"] = ((at.st_mtime_ns, at.st_size), _pins())
    return found[1]


def _pins():
    data = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    packages = {p["name"]: p for p in data.get("package", [])}
    roots = [p for p in packages.values() if "virtual" in p.get("source", {}) or "editable" in p.get("source", {})]
    todo, reached = [d["name"] for p in roots for d in p.get("dependencies", [])], {}
    while todo:
        name = todo.pop()
        if name not in reached and name in packages:
            reached[name] = packages[name]
            todo += [d["name"] for d in packages[name].get("dependencies", [])]
            todo += [d["name"] for group in packages[name].get("optional-dependencies", {}).values() for d in group]
    return _hash(data.get("requires-python"), json.dumps([reached[n] for n in sorted(reached)], sort_keys=True))


def _relative(path):
    if isinstance(path, int) or path is None:
        return None
    path = os.path.abspath(os.fsdecode(path))
    prefix = str(ROOT) + os.sep
    if not os.path.normcase(path).startswith(os.path.normcase(prefix)):
        return None
    parts = Path(path[len(prefix) :]).parts
    if (
        not parts
        or parts[0].startswith(".")
        or parts[0] == "node_modules"
        or "__pycache__" in parts
        or parts[-1] == ".DS_Store"
        or parts[-1].startswith(".tmp.")
        or "/".join(parts) in UNRECORDED
    ):
        return None
    return "/".join(parts)


def _targets(stack=None):
    stack = getattr(_own, "stack", None) if stack is None else stack
    if stack:
        return () if stack[-1] is None else (stack[-1],)
    heir = getattr(_own, "heir", None)
    return tuple(r for r in _live if not r.alone) if heir is None else heir


def heirs():
    mine = _targets()

    def begin():
        _own.heir = mine

    return begin


def _sign(path):
    try:
        found = _stat(path)
    except OSError:
        return None
    return [found.st_mtime_ns, found.st_size]


def _stop():
    sys.monitoring.set_events(_TOOL, 0)
    os.stat = _stat


@functools.cache
def _ours(file):
    return file != __file__ and _relative(file) is not None


def _ran(code, _offset):
    if not _ours(code.co_filename):
        return sys.monitoring.DISABLE
    targets = _targets()
    for recording in targets:
        recording.codes.add(code)
    if targets and len(_bare) <= len(targets) and all(r in targets for r in _bare):
        return sys.monitoring.DISABLE


def _shown(frame):
    if frame.f_code.co_filename.startswith("<frozen importlib"):
        return True
    for _ in range(8):
        if frame is None:
            return False
        if frame.f_code.co_filename.endswith(("warnings.py", "traceback.py")):
            return True
        frame = frame.f_back
    return False


def _audit(event, args):
    if not _live:
        return
    if event == "open":
        path, mode, flags = args
        reads = not set(mode) & set("wax+") if isinstance(mode, str) else not (flags or 0) & (os.O_WRONLY | os.O_RDWR)
        name = _relative(path)
        for recording in _targets() if name and not reads else ():
            recording.wrote.add(name)
        if name and reads:
            source = name.endswith(".py") and PACKAGE.name == name.split("/")[0]
            if source and _shown(sys._getframe(1)):
                return
            for recording in _targets():
                if source:
                    recording.named.setdefault(name, set()).add(WHOLE)
                elif name not in recording.files:
                    recording.files[name] = _sign(path)
    elif event in ("os.rename", "os.remove"):
        for name in filter(None, map(_relative, args[:2] if event == "os.rename" else args[:1])):
            for recording in _targets():
                recording.wrote.add(name)
    elif event in ("os.listdir", "os.scandir"):
        name = _relative(args[0] if args[0] is not None else ".")
        for recording in _targets() if name else ():
            recording.folders.add(name)
    elif event == "pickle.find_class" and args[0].split(".")[0] == PACKAGE.name:
        file = _module(args[0].replace(".", "/"))
        for recording in _targets() if file else ():
            recording.named.setdefault(file, set()).add(args[1])
    elif event == "subprocess.Popen":
        command = args[1][0] if isinstance(args[1], (list, tuple)) and args[1] else args[0]
        if command is None and isinstance(args[1], str) and args[1].strip():
            s = args[1].lstrip()
            command = s[1:].split('"', 1)[0] if s.startswith('"') else s.split(None, 1)[0]
        if command is not None:
            for recording in _targets():
                recording.ran.add(Path(os.fsdecode(command)).name)


def _asked(path, *args, **kwargs):
    if _live and kwargs.get("dir_fd") is None:
        name = _relative(path)
        if name and name.endswith(".py") and name.split("/")[0] == PACKAGE.name:
            name = None
        elif name and sys._getframe(1).f_code.co_filename.startswith("<frozen importlib"):
            name = None
        for recording in _targets() if name else ():
            recording.paths.add(name)
    return _stat(path, *args, **kwargs)


def _modules():
    return [m for name, m in list(sys.modules.items()) if name.split(".")[0] == PACKAGE.name and m is not None]


class _Importer:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name.split(".")[0] != PACKAGE.name:
            return None
        if (spec := PathFinder.find_spec(name, path, target)) and spec.loader:
            run = spec.loader.exec_module

            def exec_module(module):
                with recording(callers=0) as used:
                    used.alone = used.imports = True
                    run(module)
                used.told = True
                _imports[name] = names = used.names()
                _follows.clear()
                if (own := _relative(spec.origin)) in names["code"]:
                    ran = names["code"][own]
                    names["code"][own] = [n for n in ran if n == TOP or not n.startswith("<")]
                for outer in _targets([r for r in _own.stack if r is None or not r.imports]):
                    outer.add(names)

            spec.loader.exec_module = exec_module
        return spec


def _sources():
    return {
        "/".join(p.relative_to(ROOT).parts): (s.st_mtime_ns, s.st_size)
        for p in PACKAGE.rglob("*.py")
        for s in [_stat(p)]
    }


def _source(file):
    signed = _sign(ROOT / file) if file.split("/")[0] == PACKAGE.name else None
    return signed and tuple(signed)


class Changed(RuntimeError):
    pass


class recording:
    def __init__(self, callers=None, apart=False):
        self.callers, self.apart = callers, apart
        self.codes, self.named = set(), {}
        self.files, self.folders, self.paths, self.ran, self.wrote = {}, set(), set(), set(), set()
        self.kept, self.shared = {}, {}
        self.covered = False
        self.alone = False
        self.told = False
        self.imports = False
        self.changed = None

    def __enter__(self):
        global _before, _began
        with _beginning:
            if _before is None:
                if sys.monitoring.get_tool(_TOOL) not in (None, __name__):
                    raise RuntimeError(f"sys.monitoring tool {_TOOL} is taken by {sys.monitoring.get_tool(_TOOL)}")
                sys.monitoring.use_tool_id(_TOOL, __name__)
                for event in (sys.monitoring.events.PY_START, sys.monitoring.events.PY_RESUME):
                    sys.monitoring.register_callback(_TOOL, event, _ran)
                sys.addaudithook(_audit)
                os.stat = _asked
                atexit.register(_stop)
                _before = sorted({name for m in _modules() if (name := _relative(getattr(m, "__file__", None)))})
                sys.meta_path.insert(0, _Importer)
                with aside():
                    _began = _sources()
        self.sources = _began
        if self.apart:
            for module in (m for m in _modules() if _ours(getattr(m, "__file__", None))):
                for value in list(vars(module).values()):
                    if isinstance(value, functools._lru_cache_wrapper):
                        value.cache_clear()
            for names in _imports.values():
                self.add(names)
        frame, left = sys._getframe(1), self.callers
        while frame is not None and left != 0:
            self.codes.add(frame.f_code)
            frame, left = frame.f_back, None if left is None else left - 1
        stack = _own.__dict__.setdefault("stack", [])
        if stack and stack[-1] is not None:
            stack[-1].covered = True
        self.alone = None in stack
        stack.append(self)
        self._open(True)
        return self

    def __exit__(self, *_):
        stack = _own.stack
        stack.pop()
        if stack and stack[-1] is not None:
            stack[-1].covered = False
        self._open(False)

    def _open(self, begins):
        global _live, _bare
        with _beginning:
            _live = tuple(r for r in _live if r is not self) + (self,) * begins
            _bare = tuple(r for r in _live if not r.covered)
            sys.monitoring.set_events(_TOOL, _EVENTS if _live else 0)
            if _live:
                sys.monitoring.restart_events()

    def names(self):
        codes, named, code = self.codes, self.named, {}
        self.codes, self.named = set(), {}
        for c in codes:
            if not c.co_flags & _FUNCTION and c.co_name != TOP:
                continue
            file = _relative(c.co_filename)
            if file and file.endswith(".py") and c.co_filename != __file__:
                code.setdefault(file, set()).add(c.co_qualname)
        for file, names in named.items():
            code.setdefault(file, set()).update(names)
        for file in () if self.told else _before:
            code.setdefault(file, set()).add(WHOLE)
        self.told = True
        out = {"code": {f: sorted(n) for f, n in code.items()}, "sources": {f: self.sources.get(f) for f in code}}
        out["files"], self.files = self.files, {}
        out["kept"], self.kept = self.kept, {}
        out["shared"], self.shared = self.shared, {}
        out["changed"] = self.changed
        for k in ("folders", "paths", "ran", "wrote"):
            vals = getattr(self, k)
            setattr(self, k, set())
            out[k] = sorted(vals)
        return out

    def add(self, names):
        for file, found in names["code"].items():
            self.named.setdefault(file, set()).update(found)
            if tuple(names["sources"].get(file) or ()) != tuple(self.sources.get(file) or ()):
                self.changed = self.changed or file
        for file, signed in names["files"].items():
            if self.files.setdefault(file, signed) != signed and file not in self.wrote | set(names["wrote"]):
                self.changed = self.changed or file
        self.changed = self.changed or names["changed"]
        self.kept.update(names["kept"])
        self.shared.update(names["shared"])
        for kind in ("folders", "paths", "ran", "wrote"):
            getattr(self, kind).update(names[kind])

    def with_shared(self, spent):
        return tuple(map(sum, zip(spent, *self.shared.values())))

    def record(self, leave=()):
        with aside():
            names = self.names()
            self.add(names)
            self.told = False
            if self.changed:
                raise Changed(f"{self.changed} changed while the work ran")
            code = {}
            for file, found in names["code"].items():
                if _source(file) != self.sources.get(file):
                    raise Changed(f"{file} changed while the work ran")
                known, classes, _ = _pieces(file)
                code[file] = {piece_of(n, known, classes) for n in found}
            for file, found in (code := _reached(code)).items():
                if _source(file) != self.sources.get(file):
                    raise Changed(f"{file} changed while the work ran")
                known = _pieces(file)[0]
                code[file] = {p: known[p] for p in sorted(found)}
                if seen := _at_import(file):
                    names["files"] = seen["files"] | names["files"]
                    names["folders"] = [*names["folders"], *seen["folders"]]
            files = set(names["files"]) - set(leave)
            for file in sorted(files - set(names["wrote"])):
                if _sign(ROOT / file) != names["files"][file]:
                    raise Changed(f"{file} changed while the work ran")
            return {
                "format": FORMAT,
                "python": sys.version,
                "lock": lock(),
                "rust": rust.version(),
                "code": dict(sorted(code.items())),
                "files": {f: content(f) for f in sorted(files)},
                "folders": {f: listing(f) for f in sorted(set(names["folders"]) - set(leave))},
                "paths": {f: kind(f) for f in sorted(set(names["paths"]) - files - set(leave))},
                "ran": names["ran"],
                **({"kept": dict(sorted(names["kept"].items()))} if names["kept"] else {}),
            }


class aside:
    def __enter__(self):
        _own.__dict__.setdefault("stack", []).append(None)

    def __exit__(self, *_):
        _own.stack.pop()


def aside_call(fn, *args, **kwargs):
    with aside():
        return fn(*args, **kwargs)


def open_here():
    return _targets()


def handed():
    names = _live[0].names()
    sys.monitoring.restart_events()
    return names if any(names[k] for k in ("code", "files", "folders", "paths", "ran", "wrote", "shared")) else None


def read(*paths):
    for recording in _targets():
        for path in paths:
            if (name := _relative(path)) and name not in recording.files:
                recording.files[name] = _sign(path)


def taken(record):
    for recording in _targets():
        for file, pieces in record["code"].items():
            recording.named.setdefault(file, set()).update(pieces)
        for name in record["files"]:
            if name not in recording.files:
                recording.files[name] = _sign(ROOT / name)
        recording.folders.update(record["folders"])
        recording.paths.update(record["paths"])
        recording.ran.update(record["ran"])
        recording.kept.update(record.get("kept", {}))


def of(used):
    used.told = True
    try:
        return used.record()
    finally:
        used.told = True
        names = used.names() | {"shared": {}}
        for outer in _targets():
            outer.add(names)


def once(fn):
    made, making = {}, {}

    def make(args):
        with recording(callers=0) as used, cost.spending() as spending:
            value = fn(*args)
        used.told = True
        used.shared[f"{os.getpid()}.{next(_numbers)}"] = spending.spent
        return value, used.names()

    @functools.wraps(fn)
    def take(*args):
        if args not in made:
            with _taking:
                alone = making.setdefault(args, threading.RLock())
            with alone:
                if args not in made:
                    made[args] = make(args)
        value, names = made[args]
        for outer in _targets():
            outer.add(names)
        return value

    return take


def took(stamp, outputs):
    names = [_relative(path) for path in (stamp, *outputs)]
    if all(names):
        for recording in _targets():
            recording.kept[names[0]] = names[1:]


def content(file):
    path = ROOT / file
    try:
        at = _stat(path)
        found = _hashed.get(file)
        if not found or found[0] != (at.st_mtime_ns, at.st_size):
            with open(path, "rb") as f:
                hashed = hashlib.file_digest(f, "sha256").hexdigest()[:16]
            found = _hashed[file] = ((at.st_mtime_ns, at.st_size), hashed)
        return found[1]
    except FileNotFoundError:
        return "missing"
    except (IsADirectoryError, PermissionError):
        return "folder" if path.is_dir() else "missing"


def listing(folder):
    try:
        names = sorted(n for n in os.listdir(ROOT / folder) if not n.startswith(".") and n != "__pycache__")
    except (FileNotFoundError, NotADirectoryError):
        return "missing"
    return _hash(*names)


def kind(file):
    try:
        found = _stat(ROOT / file)
    except (FileNotFoundError, NotADirectoryError):
        return "missing"
    return "folder" if stat.S_ISDIR(found.st_mode) else f"file of {found.st_size}"


def _now(files, folders, paths, code):
    with aside():
        return {
            "format": FORMAT,
            "python": sys.version,
            "lock": lock(),
            "rust": rust.version(),
            "code": {file: _pieces(file)[0] for file in code if (ROOT / file).is_file()},
            "files": {f: content(f) for f in files},
            "folders": {f: listing(f) for f in folders},
            "paths": {f: kind(f) for f in paths},
        }


def state(files=(), folders=(), paths=(), code=()):
    now = _now(files, folders, paths, sorted({*_sources(), *code}))
    return {**now, "whole": _hash(json.dumps({file: found[WHOLE] for file, found in now["code"].items()}))}


def changed(record, now=None):
    if now is None:
        if record.get("format") != FORMAT:
            return ["format"]
        now = _now(record["files"], record["folders"], record["paths"], record["code"])
    if record.get("format") != now["format"]:
        return ["format"]
    out = [name for name in ("python", "lock", "rust") if record[name] != now[name]]
    for file, found in record["code"].items():
        moved = [piece for piece, was in found.items() if now["code"].get(file, {}).get(piece) != was]
        out += [f"code {file} {piece.rstrip('=') or TOP}" for piece in moved]
    for section, word in (("files", "file"), ("folders", "folder"), ("paths", "path")):
        out += [f"{word} {name}" for name, was in record[section].items() if now[section].get(name) != was]
    for stamp, made in record.get("kept", {}).items():
        try:
            gone = unkept(json.loads((ROOT / stamp).read_text()))
        except (OSError, ValueError, TypeError, KeyError):
            gone = True
        if gone:
            out.append(f"what made {(made or [stamp])[0]}")
    return out


def unkept(held, made=None):
    if made is not None and set(held["made"]) != set(made):
        return "made other files"
    if moved := changed(held["used"]):
        return f"{moved[0]}{f' and {len(moved) - 1} more' if len(moved) > 1 else ''} changed"
    for name, was in held["made"].items():
        if content(name) != was:
            return f"{Path(name).name} is not the file that was made"
    return None
