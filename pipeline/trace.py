"""What a piece of work used, so that its result is kept for as long as that stays as it was.

A record names the pipeline's code that ran, the files of the repository that were read (by content), the folders
that were listed (by the names in them), the paths that were only asked about (there or not), the commands that were
started, the results kept apart (kept.apart) that were taken, the locked dependencies the pipeline runs on and the
Python. Code counts by what it means: a function by its syntax tree, which comments, docstrings and formatting leave as
it is, and of a module's top level each constant, import and class by itself, as far as what ran mentions it, in its own
module or through an import (`_reached`). A function that did not run is in no record, nor is a name that nothing which
ran mentions, so an edit to it leaves the result standing. What the top level does besides giving names always counts,
and all of it where code asks for a name that it works out (`globals`, a module handed on as a value).

The work is recorded from its first line: `with trace.recording() as used:` before it imports what it runs. What an
earlier piece of work left in memory would feed it unrecorded: it gets a process of its own, or it follows others in one
process with `recording(apart=True)`, and takes from them what `once` hands on and nothing else. The code that a
process runs is that which it began with: once a file of it has changed, what runs it leaves no record (Changed).
Worker processes record what they run and hand it back (parallel.imap). A file that is no longer what it was when the
work read it, and that the work did not write itself, leaves no record (Changed). What a subprocess reads is not seen:
its command is named in the record, and the caller names its inputs. Not seen either: environment variables, the
clock, and a file's time.
"""

import ast
import atexit
import builtins
import functools
import hashlib
import json
import os
import stat
import sys
import threading
import tomllib
from importlib.machinery import PathFinder
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
FORMAT = 2
# a file's pieces beside its functions: all of it, all of its top level, and what that does besides giving names; and
# "NAME=" for each name it gives: a constant, an import, a class without its methods, what else a `def` does there
WHOLE, LEVEL, TOP = "*", "=", "<module>"
QUIET = {"cache", "cached_property", "contextmanager", "dataclass", "lru_cache", "once"}  # decorators that only give
HIDES = {*dir(builtins)}  # a name of these changes what code means that does not know the top level gives it
ANY = {"eval", "exec", "globals"}  # what finds a name of the top level that no code says
_FUNCTION = 1  # inspect.CO_OPTIMIZED: the flag of a function's code, which a class body's has not
_EVENTS = sys.monitoring.events.PY_START | sys.monitoring.events.PY_RESUME
_TOOL = sys.monitoring.PROFILER_ID
_live = ()  # the recordings open in this process, in any thread: another tuple for each that opens or closes
# .stack: what this thread opened, innermost last; None for an aside; .heir: for a thread that does a part of another
# one's work, the recordings that take what that one did when it started it (`heirs`)
_own = threading.local()
_before = None  # the pipeline's files imported before the first recording: counted whole
_beginning = threading.Lock()
_began = None  # what the files of the pipeline's code were when the first recording opened: the code in memory
_stat = os.stat
_follows = {}  # {(file, piece, whether an import runs it): the pieces it asks for}, while the sources stay (`_pieces`)
_imports = {}  # {module: the names of what importing it ran and read}, of those imported since
_parsed = {}
KNOWN = Path(".cache") / "pieces.json"  # the pieces of the sources as earlier processes found them (`_split`)
_known, _found = None, {}  # what it holds, once that is asked for, and what this process found besides
_knowing = threading.Lock()
_hashed = {}  # {file: ((time, size), content)}: a file is hashed once while it stays as it is


def _hash(*parts):
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part if isinstance(part, bytes) else str(part).encode())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


class _Split(ast.NodeTransformer):
    """Takes the functions out of a module's tree: each becomes a piece of its own, and leaves behind what its `def`
    does when the module runs (its name, its decorators and the defaults and annotations that are computed)."""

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
    """{name: what gives it} for a statement of a top level, or None for one that does something else."""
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
    """{name: (the module it is taken from, its name there)} of what the imports in `node` take from the pipeline."""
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
    """{function: the names its code takes from outside, or asks of a value} for the code of a module."""
    out = {}
    for c in code.co_consts:
        if isinstance(c, type(code)):
            function = inside or (c.co_qualname if c.co_flags & _FUNCTION else None)
            for name, names in [(function, c.co_names), *_loaded(c, function).items()]:
                out.setdefault(name, set()).update(names)
    return out


def _mentions(nodes, file, given, imported, loaded=None):
    """What code says of top levels: the names of its own (those `given` there), and "module:name.name" for what it
    asks of one it imports, "module:name" too for one it hands on as a value. `loaded`: for a function, `_loaded` of it:
    any other name it says is its own."""
    out = set()
    if loaded is not None:
        given, imported = given & loaded, {name: at for name, at in imported.items() if name in loaded}
    for node in nodes:
        known, said = imported | _imported(node, file), set()
        if isinstance(node, (ast.Import, ast.ImportFrom)):  # it hands on a name; to import a module asks nothing of it
            out |= {f"{at}:{name}?" for at, name in _imported(node, file).values()}
            continue
        for x in ast.walk(node):  # an attribute comes before what it is asked of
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
                said.add(id(x.target))  # a field of a class may be called as a module is
    return sorted(out)


def pieces(source, file):
    """{piece: hash} of the source of a module, the file of this path: every function and method by its qualified name,
    every name its top level gives ("NAME="), what that does besides (TOP), all of it (LEVEL) and the whole file
    (WHOLE); its classes' qualified names; and what each piece mentions of top levels (`_mentions`). Comments,
    docstrings and formatting change none."""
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
            continue  # no import runs it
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
    # a `def` that gives no more than its name is all in its function's piece
    plain = {n for n, by in names.items() if all(isinstance(x, ast.Expr) and len(x.value.elts) == 1 for x in by)}
    parts = split.functions | {f"{name}=": by for name, by in names.items() if name not in plain} | {TOP: does}
    found = {WHOLE: whole, LEVEL: _hash(ast.dump(tree))} | {p: _hash(*map(ast.dump, by)) for p, by in parts.items()}
    loaded = _loaded(compile(source, file, "exec")) | {None: None}
    mentions = {p: _mentions(by, file, given, imported, loaded.get(p)) for p, by in parts.items()}
    return found, split.classes, mentions


def piece_of(qualname, known, classes):
    """The piece that the code object of this qualified name belongs to: its function, with all that is nested in it;
    its class for a class body and a lambda or generator written there; the module's top level for one written there;
    and the whole file for code that no `def` of the file accounts for."""
    name = qualname.split(".<locals>", 1)[0]
    if name in known:
        return name
    inside, _, last = name.rpartition(".")
    if name in classes or last.startswith("<") and (not inside or inside in classes):
        own = f"{name.split('.')[0]}="
        return own if own in known else LEVEL
    return WHOLE


_SPLITTER = _hash(Path(__file__).read_bytes(), sys.version)  # what else the pieces of a source come from


def _left():
    """{file: [what its pieces come from, the pieces, the classes, what they mention]}, as earlier processes left them
    (KNOWN)."""
    try:
        return json.loads((ROOT / KNOWN).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _split(file, source):
    """`pieces` of a file's source, as an earlier process found them where it was the same: taking a source apart takes
    a hundred times as long as reading it, and every command needs the pieces of most files."""
    global _known
    made_from = _hash(_SPLITTER, source)
    with _knowing:
        if _known is None:
            _known = _left()
        if _known.get(file, [None])[0] != made_from:
            found, classes, mentions = pieces(source, file)
            _known[file] = _found[file] = [made_from, found, sorted(classes), mentions]
        _, found, classes, mentions = _known[file]
    return found, set(classes), mentions


def _hand_on():
    """Leave what this process found in the sources to those after it. A record does: a process that only asks whether
    results stand (`pipeline status`) writes no file."""
    path = ROOT / KNOWN
    with _knowing:
        if _found:
            tmp = path.with_name(f".tmp.{os.getpid()}.{path.name}")
            try:
                try:
                    path.parent.mkdir(exist_ok=True)
                    tmp.write_text(json.dumps(_left() | _found), encoding="utf-8")
                    os.replace(tmp, path)
                    _found.clear()
                finally:
                    tmp.unlink(missing_ok=True)
            except OSError:  # another process holds one of the two just now: a later record leaves it
                pass


def _pieces(file):
    """`pieces` of a file of the repository (by its path relative to it), read once while the file stays as it is."""
    path = ROOT / file
    at = _stat(path)
    found = _parsed.get(file)
    if not found or found[0] != (at.st_mtime_ns, at.st_size):
        found = _parsed[file] = ((at.st_mtime_ns, at.st_size), _split(file, path.read_text(encoding="utf-8")))
        _follows.clear()
    return found[1]


def _module(at):
    """The file of the module at this path from the repository, or None."""
    return next((f for f in (f"{at}.py", f"{at}/__init__.py") if (ROOT / f).is_file()), None)


def _asked_of(at, path):
    """Where "name.name", asked of the module at `at`, leads: [(the file of a module, the name asked of it, or None for
    the module itself)], more than one where a module has the name from another."""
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
    """What ran and was read as the module of a file was imported (`names`), or None where no recording saw it. Nothing
    for one that this process has not imported: a worker or the record of a kept result named it with all of that."""
    name = file.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
    return _imports.get(name) if name in sys.modules else {"code": {}, "files": {}, "folders": ()}


def _asks(file, piece, importing):
    """What a piece of a file asks of top levels, as (file, piece, whether an import runs it): the names that its code
    mentions, and where an import ran it that no recording saw, the functions and classes it names too."""
    if (known := _follows.get((file, piece, importing))) is not None:
        return known
    pieces, _, mentions = _pieces(file)
    asked = set()
    if piece in (WHOLE, LEVEL):
        for part in mentions:
            if (given := part == TOP or part.endswith("=")) or piece == WHOLE:
                asked |= _asks(file, part, importing or given)
    if f"{(own := piece.split('.')[0])}=" in pieces:  # of a function what its `def` does, of a method its class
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
    """{file: its pieces} of what ran, with all that it asks of top levels and what giving those names asks for in turn;
    always with what the top level of its file does besides."""
    todo = [(file, p, p == TOP or p.endswith("=")) for file, ran in code.items() for p in {*ran, TOP}]
    done, imported = set(), set()
    while todo:
        if (one := todo.pop()) in done:
            continue
        done.add(one)
        todo += _asks(*one)
        if one[2] and one[0] not in imported and (seen := _at_import(one[0])):  # the functions that gave its names
            imported.add(one[0])
            for file, ran in seen["code"].items():
                todo += [(file, piece_of(n, *_pieces(file)[:2]), False) for n in ran if n != TOP]
    out = {}
    for file, piece, _ in done:
        out.setdefault(file, set()).add(piece)
    return {file: {WHOLE} if WHOLE in found else found for file, found in out.items()}


def lock():
    """The hash of what uv.lock pins of the packages the pipeline runs on: those its dependencies reach, without the
    development tools and without the project's own version, which a release moves."""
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
    """A path as the record names it (relative to the repository, with /), or None for one that does not count: a
    file descriptor, a path outside the repository, a hidden folder of it (.venv, .git, .cache), node_modules and
    Python's own caches."""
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
        or parts[-1].startswith(".tmp.")  # what kept.py writes beside a file and moves there
    ):
        return None
    return "/".join(parts)


def _targets(stack=None):
    """The recordings that what happens in this thread belongs to: the one it opened last (none inside an aside), or,
    for a thread that opened none, those of the thread whose work it does (`heirs`); where none was named, every open
    one but those opened aside, which take their own thread's work only. `stack`: what it opened, where not all of it
    counts."""
    stack = getattr(_own, "stack", None) if stack is None else stack
    if stack:
        return () if stack[-1] is None else (stack[-1],)
    heir = getattr(_own, "heir", None)
    return tuple(r for r in _live if not r.alone) if heir is None else heir


def heirs():
    """For threads that do a part of this one's work: a function for each to begin with (`initializer` of a pool), by
    which what they do belongs to the recordings that take what this thread does now, and to no other work beside it."""
    mine = _targets()

    def begin():
        _own.heir = mine

    return begin


def _sign(path):
    """What tells a file from a later one of its name without reading it: its time and size; None for none there."""
    try:
        found = _stat(path)
    except OSError:
        return None
    return [found.st_mtime_ns, found.st_size]


def _stop():
    """At the interpreter's end, before it takes this module apart: nothing calls into it after that."""
    sys.monitoring.set_events(_TOOL, 0)
    os.stat = _stat


def _ran(code, _offset):
    targets = _targets()
    for recording in targets:
        recording.codes.add(code)
    # no more of this code object until a recording opens or comes back to the top, if every open one has it now
    if targets and all(r.covered or r in targets for r in _live):
        return sys.monitoring.DISABLE


def _shown(frame):
    """Whether the pipeline's code is opened by an import, or for a line that a warning or a traceback shows (through
    linecache): neither is the work reading it."""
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
                return  # the code that runs is recorded piece by piece
            for recording in _targets():
                if source:  # the pipeline's code read as text (for a key, a message): all of it, as code counts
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
    elif event == "pickle.find_class" and args[0].split(".")[0] == PACKAGE.name:  # no code names the class it loads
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
    """os.stat, which a recording replaces: a path that is only asked about (exists, is_dir) counts as read."""
    if _live and kwargs.get("dir_fd") is None:
        name = _relative(path)
        if name and name.endswith(".py") and name.split("/")[0] == PACKAGE.name:
            name = None  # the pipeline's own code: it counts by being imported and run
        elif name and sys._getframe(1).f_code.co_filename.startswith("<frozen importlib"):
            name = None  # an import looking for a module where the work runs
        for recording in _targets() if name else ():
            recording.paths.add(name)
    return _stat(path, *args, **kwargs)


def _modules():
    """The pipeline's modules that this process has imported."""
    return [m for name, m in list(sys.modules.items()) if name.split(".")[0] == PACKAGE.name and m is not None]


class _Importer:
    """Imports the pipeline's modules, each in a recording of its own, whose names are kept: a later piece of work that
    finds the module imported is told what importing it ran and read."""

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
                if (own := _relative(spec.origin)) in names["code"]:  # a generator written there is in what it gives
                    ran = names["code"][own]
                    names["code"][own] = [n for n in ran if n == TOP or not n.startswith("<")]
                # not to the module that imports this one: what that one's own import ran and read stays apart
                for outer in _targets([r for r in _own.stack if r is None or not r.imports]):
                    outer.add(names)

            spec.loader.exec_module = exec_module
        return spec


def _sources():
    """{file: (time, size)} of the pipeline's code as it is now."""
    return {
        "/".join(p.relative_to(ROOT).parts): (s.st_mtime_ns, s.st_size)
        for p in PACKAGE.rglob("*.py")
        for s in [_stat(p)]
    }


def _source(file):
    """What `_sources` says of one file as it is now, None for none there or for code that is not the pipeline's."""
    signed = _sign(ROOT / file) if file.split("/")[0] == PACKAGE.name else None
    return signed and tuple(signed)


class Changed(RuntimeError):
    """The pipeline's code changed while the work ran: what it used cannot be said."""


class recording:
    """`with recording() as used:` records the block; `used.record()` is what it used. A recording opened inside
    another takes what its thread does for itself (the outer one is told what it needs with `read`). `callers`:
    how many functions up the stack count as run by the work (those that decide what it does); None for all. `apart`:
    one of several pieces of work that a process does one after the other, each with a record that stands by itself:
    what importing the modules ran that it finds imported counts as its own, and it finds the functools caches of the
    pipeline empty. What else a piece leaves in a module's memory, the next must take through `once`."""

    def __init__(self, callers=None, apart=False):
        self.callers, self.apart = callers, apart
        self.codes, self.named = set(), {}
        self.files, self.folders, self.paths, self.ran, self.wrote = {}, set(), set(), set(), set()
        self.kept = {}  # results kept.apart keeps that the work took: {stamp: [their files]}
        self.covered = False  # a recording opened above it in its thread takes what happens there
        self.alone = False  # opened aside (beside other work, as the checks outside Python): its thread's work only
        self.told = False  # whether `names` has given the files imported before any recording
        self.imports = False  # of an import (_Importer)

    def __enter__(self):
        global _before, _began
        with _beginning:  # two threads may open the first recording at once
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
            for module in _modules():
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
        """List it among those that are open, or no longer, while other threads may do the same."""
        global _live
        with _beginning:
            _live = tuple(r for r in _live if r is not self) + (self,) * begins
            sys.monitoring.set_events(_TOOL, _EVENTS if _live else 0)
            if _live:
                sys.monitoring.restart_events()

    def names(self):
        """What was used so far, by name, and forgotten here: what a worker process hands back for `add`."""
        codes, named, code = self.codes, self.named, {}
        self.codes, self.named = set(), {}  # first: what runs meanwhile, here or in another thread, is for the next
        for c in codes:
            if not c.co_flags & _FUNCTION and c.co_name != TOP:
                continue  # a class body runs as its module is imported: the class counts where it is asked for
            file = _relative(c.co_filename)
            if file and file.endswith(".py") and c.co_filename != __file__:  # this file counts whole (_before)
                code.setdefault(file, set()).add(c.co_qualname)
        for file, names in named.items():
            code.setdefault(file, set()).update(names)
        for file in () if self.told else _before:
            code.setdefault(file, set()).add(WHOLE)
        self.told = True
        out = {"code": {f: sorted(n) for f, n in code.items()}, "sources": {f: self.sources.get(f) for f in code}}
        out["files"], self.files = self.files, {}
        out["kept"], self.kept = self.kept, {}
        for k in ("folders", "paths", "ran", "wrote"):
            vals = getattr(self, k)
            setattr(self, k, set())
            out[k] = sorted(vals)
        return out

    def add(self, names):
        """Take in what a worker process used (its `names`)."""
        for file, found in names["code"].items():
            self.named.setdefault(file, set()).update(found)
            if tuple(names["sources"].get(file) or ()) != tuple(self.sources.get(file) or ()):
                raise Changed(f"{file} changed while the work ran")
        for file, signed in names["files"].items():
            if self.files.setdefault(file, signed) != signed and file not in self.wrote | set(names["wrote"]):
                raise Changed(f"{file} changed while the work ran")
        self.kept.update(names["kept"])
        for kind in ("folders", "paths", "ran", "wrote"):
            getattr(self, kind).update(names[kind])

    def record(self, leave=()):
        """What the work used, as `changed` reads it. `leave`: paths the work reads that are no input of it (what it
        writes anew on every run). Raises Changed if a file of the code that ran is no longer what it was when the
        recording opened, or a file that was read, and not written by the work itself, what it was then."""
        with aside():
            names = self.names()
            self.add(names)  # kept: a recording may be read more than once
            self.told = False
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
                if seen := _at_import(file):  # a name it gives may come from what it read there
                    names["files"] = seen["files"] | names["files"]
                    names["folders"] = [*names["folders"], *seen["folders"]]
            _hand_on()
            files = set(names["files"]) - set(leave)
            for file in sorted(files - set(names["wrote"])):
                if _sign(ROOT / file) != names["files"][file]:
                    raise Changed(f"{file} changed while the work ran")
            return {
                "format": FORMAT,
                "python": sys.version,
                "lock": lock(),
                "code": dict(sorted(code.items())),
                "files": {f: content(f) for f in sorted(files)},
                "folders": {f: listing(f) for f in sorted(set(names["folders"]) - set(leave))},
                "paths": {f: kind(f) for f in sorted(set(names["paths"]) - files - set(leave))},
                "ran": names["ran"],
                **({"kept": dict(sorted(names["kept"].items()))} if names["kept"] else {}),
            }


class aside:
    """`with aside():` what this thread does in the block is in no recording: the work of deciding whether a kept
    result still stands, which reads the code and the files only to compare them."""

    def __enter__(self):
        _own.__dict__.setdefault("stack", []).append(None)

    def __exit__(self, *_):
        _own.stack.pop()


def aside_call(fn, *args, **kwargs):
    """Run `fn(*args, **kwargs)` inside `aside()` from entry: for thread-pool workers so even `fn`'s own PY_START
    fires under `aside()` instead of leaking into another thread's active recording."""
    with aside():
        return fn(*args, **kwargs)


def open_here():
    """The recordings that take what this thread does, for `add` with what its worker processes hand back."""
    return _targets()


def handed():
    """In a worker process, which records for as long as it lives: what it used since it was last asked, for the
    `add` of the recording that waits for its results; None for nothing new."""
    names = _live[0].names()
    sys.monitoring.restart_events()  # what the next item runs again is told again: another piece of work may ask for it
    return names if any(names[k] for k in ("code", "files", "folders", "paths", "ran", "wrote")) else None


def read(*paths):
    """Count these files as read by the work being recorded in this thread: the result of other work that it takes
    over in memory, by the file that holds it."""
    for recording in _targets():
        for path in paths:
            if (name := _relative(path)) and name not in recording.files:
                recording.files[name] = _sign(path)


def taken(record):
    """Count what a record names (`of`) as used by the work recorded in this thread: for a kept result taken as it is
    (kept.py), which the work did not make."""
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
    """The record of what `used`, a recording opened inside the work of this thread and closed, used: the code that ran
    in it and what that asks of top levels (the files imported before it opened count by those pieces, not whole), and
    what it read; `changed` tells when it no longer holds. The recordings open in this thread are told all of it."""
    used.told = True
    try:
        return used.record()
    finally:  # a record that cannot be made still hands on: theirs cannot be made either
        used.told = True
        names = used.names()
        for outer in _targets():
            outer.add(names)


def once(fn):
    """`functools.cache` for a value that several pieces of work take in one process: it is made in a recording of its
    own, and every taker is told what making it used, as if it had made the value itself."""
    made = {}

    @functools.wraps(fn)
    def take(*args):
        if args not in made:
            with recording(callers=0) as used:
                value = fn(*args)
            used.told = True
            made[args] = value, used.names()
        value, names = made[args]
        for outer in _targets():
            outer.add(names)
        return value

    return take


def took(stamp, outputs):
    """Count the result that `kept.apart` keeps by `stamp`, in its files `outputs`, as taken by the work being
    recorded in this thread: `changed` then also asks whether that result still stands."""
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
    """The repository as a record is compared with it: every piece of the files `code`, these files, folders and paths,
    the dependencies and the Python."""
    with aside():
        return {
            "format": FORMAT,
            "python": sys.version,
            "lock": lock(),
            "code": {file: _pieces(file)[0] for file in code if (ROOT / file).is_file()},
            "files": {f: content(f) for f in files},
            "folders": {f: listing(f) for f in folders},
            "paths": {f: kind(f) for f in paths},
        }


def state(files=(), folders=(), paths=(), code=()):
    """The repository as any record is compared with it: every file of the pipeline (and those `code` names beside
    them), these files, folders and paths, the dependencies and the Python; and `whole`, one hash of all the
    pipeline's code, which stays through an edit of comments, docstrings and formatting."""
    now = _now(files, folders, paths, sorted({*_sources(), *code}))
    return {**now, "whole": _hash(json.dumps({file: found[WHOLE] for file, found in now["code"].items()}))}


def changed(record, now=None):
    """What a record names that is no longer as it was, as a list of words ("code pipeline/pose.py slerp",
    "file rig/joints.yaml"); empty while the result made with it stands. `now`: a `state` that covers the record
    (else what the record names is read, and no more of the code than that)."""
    if now is None:
        if record.get("format") != FORMAT:
            return ["format"]
        now = _now(record["files"], record["folders"], record["paths"], record["code"])
    if record.get("format") != now["format"]:
        return ["format"]
    out = [name for name in ("python", "lock") if record[name] != now[name]]
    for file, found in record["code"].items():
        moved = [piece for piece, was in found.items() if now["code"].get(file, {}).get(piece) != was]
        out += [f"code {file} {piece.rstrip('=') or TOP}" for piece in moved]
    for section, word in (("files", "file"), ("folders", "folder"), ("paths", "path")):
        out += [f"{word} {name}" for name, was in record[section].items() if now[section].get(name) != was]
    # a result kept apart stands while its own record does: an edit to code that ran only where it was made counts too
    for stamp, made in record.get("kept", {}).items():
        try:
            gone = unkept(json.loads((ROOT / stamp).read_text()))
        except (OSError, ValueError, TypeError, KeyError):  # no record of what made it
            gone = True
        if gone:
            out.append(f"what made {(made or [stamp])[0]}")
    return out


def unkept(held, made=None):
    """Why a kept result no longer stands, or None: `held` is its stamp (kept.py: the record `used` of what made it and
    the files it `made`, by content). Its record has changed, or a file it made is not the one that was made, or it
    made other files than `made` names (paths from the repository), where given."""
    if made is not None and set(held["made"]) != set(made):
        return "made other files"
    if moved := changed(held["used"]):
        return f"{moved[0]}{f' and {len(moved) - 1} more' if len(moved) > 1 else ''} changed"
    for name, was in held["made"].items():
        if content(name) != was:
            return f"{Path(name).name} is not the file that was made"
    return None
