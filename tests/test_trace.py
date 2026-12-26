"""trace.py and kept.apart on a small repository of their own: the real modules, with work written here."""

import dis
import importlib
import inspect
import itertools
import json
import shutil
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pipeline import carry, parallel, trace

REAL = Path(trace.__file__).parent
LOCK = """version = 1
requires-python = "==3.13.*"

[[package]]
name = "small"
version = "1.0.0"
source = { virtual = "." }
dependencies = [{ name = "runs" }]

[package.dev-dependencies]
dev = [{ name = "tool" }]

[[package]]
name = "runs"
version = "2.0"
dependencies = [{ name = "below" }]

[[package]]
name = "below"
version = "0.1"

[[package]]
name = "tool"
version = "9.0"
"""
FILES = {
    "pipeline/a.py": '''
        """A module."""
        from pathlib import Path
        from . import b
        from .paths import ROOT

        LIMIT = 3


        def f(x):
            """What f does."""
            return b.g(x) + LIMIT  # a comment


        def unused(x):
            return x * 2


        def reads():
            return (ROOT / "rig" / "data.yaml").read_text()


        def lists():
            return sorted(p.name for p in (ROOT / "rig" / "motion").iterdir())


        def asks():
            return (ROOT / "rig" / "optional.yaml").exists()


        class Thing:
            SIDES = ("left", "right")

            def size(self):
                return len(self.SIDES)
    ''',
    "pipeline/b.py": """
        import functools

        SEEN = []


        def g(x):
            return x + 1


        @functools.cache
        def table():
            SEEN.append("made")
            return {"one": 1}


        def double(x):
            return 2 * x


        def setup(value):
            SEEN.append(value)


        def at_import():
            return 5


        START = at_import()
    """,
    "pipeline/made.py": """
        from . import b
        from .paths import BUILD, ROOT


        def write():
            BUILD.mkdir(exist_ok=True)
            (BUILD / "made.txt").write_text(str(b.table()["one"] + helper()) + (ROOT / "rig" / "data.yaml").read_text())
            print("made it")


        def write_other():
            BUILD.mkdir(exist_ok=True)
            (BUILD / "other.txt").write_text(str(b.table()["one"]))


        def helper():
            return 1
    """,
    "rig/data.yaml": "x: 1\n",
    "rig/motion/one.yaml": "",
    "uv.lock": LOCK,
}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository with the real trace, kept, parallel and paths modules and the work above; `trace` here reads it."""
    for name in ("__init__", "trace", "kept", "parallel", "paths"):
        (tmp_path / "pipeline").mkdir(exist_ok=True)
        shutil.copy(REAL / f"{name}.py", tmp_path / "pipeline" / f"{name}.py")
    for name, text in FILES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(textwrap.dedent(text).lstrip("\n") if name.endswith(".py") else text)
    monkeypatch.setattr(trace, "ROOT", tmp_path)
    monkeypatch.setattr(trace, "PACKAGE", tmp_path / "pipeline")
    monkeypatch.setattr(trace, "_parsed", {})
    monkeypatch.setattr(trace, "_known", None)
    monkeypatch.setattr(trace, "_found", {})
    return tmp_path


def run(repo, work, check=True):
    """The record of `work` (Python, run inside a recording in a process of its own in the repository)."""
    script = "import json\nfrom pipeline import trace\nwith trace.recording() as used:\n"
    script += textwrap.indent(textwrap.dedent(work), "    ") + "\nprint(json.dumps(used.record()))\n"
    done = subprocess.run([sys.executable, "-c", script], cwd=repo, capture_output=True, text=True)
    if check and done.returncode:
        raise AssertionError(done.stderr)
    return json.loads(done.stdout.splitlines()[-1]) if check else done


def edit(repo, name, old, new):
    path = repo / name
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def test_a_record_names_the_functions_that_ran_and_what_they_mention_of_the_top_level(repo):
    used = run(repo, "from pipeline import a\na.f(1)")
    assert set(used["code"]["pipeline/a.py"]) == {"<module>", "f", "LIMIT=", "b="}
    # at_import ran when b was imported: it made a value the module keeps
    assert set(used["code"]["pipeline/b.py"]) == {"<module>", "g", "at_import"}
    assert used["code"]["pipeline/trace.py"].keys() == {"*"}  # imported before the recording opened
    assert trace.changed(used) == []


def test_only_the_code_that_a_record_names_is_read_to_compare_it(repo):
    used = run(repo, "from pipeline import a\na.f(1)")
    (repo / "pipeline" / "half_written.py").write_text("def (")
    assert trace.changed(used) == []


def test_comments_docstrings_and_formatting_change_no_record(repo):
    used = run(repo, "from pipeline import a\na.f(1)")
    edit(repo, "pipeline/a.py", '"""What f does."""', '"""Something else is said here."""\n    # and a comment')
    edit(repo, "pipeline/a.py", "return b.g(x) + LIMIT  # a comment", "return (b.g( x )\n        + LIMIT)")
    edit(repo, "pipeline/a.py", '"""A module."""', "# no docstring any more")
    assert trace.changed(used) == []


def test_a_source_is_taken_apart_once_for_all_processes_and_again_when_it_changes(repo, monkeypatch):
    apart, asked = trace.pieces, []
    monkeypatch.setattr(trace, "pieces", lambda source, file: asked.append(source) or apart(source, file))

    def later():  # as a process that begins now
        monkeypatch.setattr(trace, "_parsed", {})
        monkeypatch.setattr(trace, "_known", None)
        monkeypatch.setattr(trace, "_found", {})
        asked.clear()

    used = run(repo, "from pipeline import a\na.f(1)")
    assert trace.changed(used) == [] and not asked  # the process of the work left what it found
    source = (repo / "pipeline/a.py").read_text()
    edit(repo, "pipeline/a.py", "return b.g(x) + LIMIT", "return LIMIT + b.g(x)")
    later()
    assert trace.changed(used) == ["code pipeline/a.py f"] and asked == [(repo / "pipeline/a.py").read_text()]
    later()  # who only asked left nothing
    assert trace.changed(used) == ["code pipeline/a.py f"] and len(asked) == 1
    (repo / "pipeline/a.py").write_text(source)
    later()
    assert trace.changed(used) == [] and not asked
    (repo / trace.KNOWN).write_text('{"pipeline/a.py": ["')  # a file that is none counts for nothing
    later()
    assert trace.changed(used) == [] and source in asked


def test_a_file_of_split_sources_that_is_held_open_ends_no_work(repo, monkeypatch):
    def refused(*_, **__):
        raise PermissionError("held by a virus scanner")

    monkeypatch.setattr(trace.os, "replace", refused)
    monkeypatch.setattr(Path, "unlink", refused)
    trace._pieces("pipeline/a.py")
    trace._hand_on()
    assert trace._found  # a later record leaves it


def test_an_edit_counts_where_the_code_ran_and_only_there(repo):
    used = run(repo, "from pipeline import a\na.f(1)")
    edit(repo, "pipeline/a.py", "return x * 2", "return x * 3")  # a function the work never ran
    edit(repo, "pipeline/b.py", "return 2 * x", "return x + x")
    assert trace.changed(used) == []
    edit(repo, "pipeline/b.py", "return x + 1", "return 1 + x")
    assert trace.changed(used) == ["code pipeline/b.py g"]
    edit(repo, "pipeline/a.py", "LIMIT = 3", "LIMIT = 4")  # a constant that f mentions
    assert trace.changed(used) == ["code pipeline/a.py LIMIT", "code pipeline/b.py g"]


def test_a_name_that_nothing_which_ran_mentions_may_come_go_and_change(repo):
    used = run(repo, "from pipeline import a\na.f(1)")
    edit(repo, "pipeline/a.py", "LIMIT = 3", "import os\n\nOTHER = os.sep\nLIMIT = 3")
    edit(repo, "pipeline/a.py", "class Thing:", "class More:\n    SIDES = ()\n\n\nclass Thing:")
    edit(repo, "pipeline/a.py", "def unused(x):", "@functools.cache\ndef unused(x, more=OTHER):")
    edit(repo, "pipeline/a.py", "def reads():", "def renamed():")
    edit(repo, "pipeline/b.py", "SEEN = []", "SEEN = [0]")
    assert trace.changed(used) == []


@pytest.mark.parametrize(
    "old, new",
    [
        ("LIMIT = 3", "LIMIT = 3\nprint(LIMIT)"),
        ("LIMIT = 3", "LIMIT = 3\nfor side in Path('.').iterdir():\n    LIMIT += 1"),
        ("def unused(x):", "@b.setup\ndef unused(x):"),  # who knows what else it does with the function
        ("def unused(x):", "def sum(x):"),  # f would mean another one by a builtin's name
    ],
)
def test_what_a_top_level_does_besides_giving_names_always_counts(repo, old, new):
    used = run(repo, "from pipeline import a\na.f(1)")
    edit(repo, "pipeline/a.py", old, new)
    assert trace.changed(used) == ["code pipeline/a.py <module>"]


SIZES = """
    from .paths import ROOT

    BASE = 2


    def doubled(x):
        return 2 * x


    def unused():
        return BASE


    WIDE = doubled(BASE)
    READ = (ROOT / "rig" / "data.yaml").read_text()
"""
AGAIN = """
    from . import sizes
    from .sizes import WIDE as BROAD
"""
USERS = """
    from . import again, sizes
    from .sizes import BASE as SMALL


    def by_attribute():
        return sizes.WIDE


    def by_name():
        return SMALL


    def by_another_module():
        return again.BROAD


    def through_another_module():
        return again.sizes.BASE


    def by_an_import_of_its_own():
        from .sizes import BASE

        return BASE


    def by_a_module_handed_on():
        return getattr(sizes, "BA" + "SE")


    def by_a_name_worked_out():
        return globals()["SM" + "ALL"]
"""


def test_a_result_kept_inside_other_work_counts_the_names_it_takes_from_other_modules_and_what_gave_them(repo):
    """What imported the modules is not in its record: the functions that gave a name as its module was imported count
    with the name."""
    for name, text in (("sizes", SIZES), ("users", USERS), ("again", AGAIN)):
        (repo / "pipeline" / f"{name}.py").write_text(textwrap.dedent(text))
    script = """
        import inspect, json
        from pipeline import trace
        records = {}
        with trace.recording():
            from pipeline import users
            for name, work in inspect.getmembers(users, inspect.isfunction):
                with trace.recording(callers=0) as used:
                    work()
                records[name] = trace.of(used)
        print(json.dumps(records))
    """
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(script)], cwd=repo, capture_output=True, text=True)
    assert not done.returncode, done.stderr
    records = json.loads(done.stdout)
    path = repo / "pipeline" / "sizes.py"
    text = path.read_text()

    def moved(old, new):
        """The work whose result no longer stands after an edit of sizes.py."""
        edit(repo, "pipeline/sizes.py", old, new)
        found = {name.removeprefix("by_") for name, record in records.items() if trace.changed(record)}
        path.write_text(text)
        return found

    all_of_them = {name.removeprefix("by_") for name in records}
    assert len(all_of_them) == 7 and moved("return BASE", "return 0") == set()
    assert moved("BASE = 2", "BASE = 3") == moved("return 2 * x", "return x + x") == all_of_them
    assert moved("BASE = 2", "BASE = 2\nMORE = 1") == {"a_module_handed_on"}
    assert moved("WIDE = doubled(BASE)", "WIDE = BASE * 2") == {"attribute", "another_module", "a_module_handed_on"}
    assert all("rig/data.yaml" in record["files"] for record in records.values())


def test_what_a_def_or_a_class_does_when_its_module_runs_counts_with_its_name(repo):
    used = run(repo, "from pipeline import a, b\nb.table()")
    edit(repo, "pipeline/b.py", "@functools.cache\n", "")
    assert trace.changed(used) == ["code pipeline/b.py table", "code pipeline/b.py table"]  # its `def` and its code
    method = run(repo, "from pipeline import a\na.Thing().size()")
    (repo / "thing.pkl").write_bytes(b"cpipeline.a\nThing\n.")  # the class by its name, as in a pickled instance
    loaded = run(repo, "import pickle\nlen(pickle.loads(open('thing.pkl', 'rb').read()).SIDES)")
    other = run(repo, "from pipeline import a\na.f(1)")
    edit(repo, "pipeline/a.py", '("left", "right")', '("left",)')  # a class body runs with its module
    assert all(trace.changed(used) == ["code pipeline/a.py Thing"] for used in (method, loaded))
    assert trace.changed(other) == []
    used = run(repo, "from pipeline import a\na.f(1)")
    edit(repo, "pipeline/a.py", "return len(self.SIDES)", "return 2")  # a method nobody called
    assert trace.changed(used) == []
    assert trace.changed(run(repo, "from pipeline import a\na.Thing().size()")) == []
    edit(repo, "pipeline/a.py", "return 2", "return 1 + 1")
    assert trace.changed(run(repo, "from pipeline import a\na.f(1)")) == []


def test_every_name_of_a_top_level_that_the_pipelines_bytecode_loads_is_one_that_its_piece_asks_for(monkeypatch):
    if importlib.util.find_spec("bpy") is None:  # GitHub installs no Blender
        for name in ("bpy", "mathutils"):
            monkeypatch.setitem(sys.modules, name, MagicMock())
    seen, missed = 0, []
    for path in sorted(REAL.rglob("*.py")):
        file = path.relative_to(REAL.parent).as_posix()
        module = importlib.import_module(file.removesuffix(".py").removesuffix("/__init__").replace("/", "."))
        known, classes, _ = trace._pieces(file)
        for code in _codes(compile(path.read_text(encoding="utf-8"), file, "exec")):
            piece = trace.piece_of(code.co_qualname, known, classes)
            asked = {(f, p) for f, p, _ in trace._asks(file, piece, False)} | {(file, piece)}
            for op, then in itertools.pairwise(dis.get_instructions(code)):
                if op.opname not in ("LOAD_GLOBAL", "LOAD_NAME"):
                    continue
                loaded, value = [(file, op.argval)], vars(module).get(op.argval)
                if inspect.ismodule(value) and value.__name__.startswith("pipeline.") and then.opname == "LOAD_ATTR":
                    loaded.append((Path(value.__file__).relative_to(REAL.parent).as_posix(), then.argval))
                for there, name in loaded:
                    seen += 1
                    if f"{name}=" in trace._pieces(there)[0] and (there, f"{name}=") not in asked:
                        missed.append(f"{file} {piece}: {there} {name}")
    assert not missed and seen > 5000


def _codes(module):
    """The code of every function and class body of a module, those within others too."""
    for code in module.co_consts:
        if inspect.iscode(code):
            yield code
            yield from _codes(code)


def test_code_nested_in_a_function_belongs_to_it_and_unaccounted_code_to_the_whole_file():
    source = "class C:\n    def m(self):\n        return [lambda: 1]\n\ndef f():\n    pass\n"
    known, classes, _ = trace.pieces(source, "pipeline/c.py")
    assert set(known) == {"*", "=", "<module>", "C=", "C.m", "f"} and classes == {"C"}
    assert trace.piece_of("C.m.<locals>.<lambda>", known, classes) == "C.m"
    assert trace.piece_of("f.<locals>.Inner.method", known, classes) == "f"
    assert trace.piece_of("<module>", known, classes) == "<module>"
    assert trace.piece_of("C", known, classes) == trace.piece_of("C.<lambda>", known, classes) == "C="
    assert trace.piece_of("<lambda>", known, classes) == "="  # it may be in what any name of the top level holds
    assert trace.piece_of("made_elsewhere", known, classes) == "*"
    assert trace.piece_of("C.added_later", known, classes) == "*"


def test_files_count_by_content_folders_by_their_names_and_asked_paths_by_being_there(repo):
    used = run(repo, "from pipeline import a\na.reads(), a.lists(), a.asks()")
    assert set(used["files"]) == {"rig/data.yaml"} and set(used["folders"]) == {"rig/motion"}
    assert used["paths"] == {"rig/optional.yaml": "missing"}
    (repo / "rig" / "data.yaml").write_text("x: 1\n")
    (repo / "rig" / "unread.yaml").write_text("y: 2\n")
    (repo / "rig" / "motion" / ".DS_Store").write_text("")
    assert trace.changed(used) == []
    (repo / "rig" / "data.yaml").write_text("x: 2\n")
    (repo / "rig" / "motion" / "two.yaml").write_text("")
    (repo / "rig" / "optional.yaml").write_text("")
    assert trace.changed(used) == ["file rig/data.yaml", "folder rig/motion", "path rig/optional.yaml"]


def test_only_the_repositorys_own_files_count_and_none_it_hides(repo):
    (repo / ".cache").mkdir()
    (repo / ".cache" / "note").write_text("")
    outside = repo.parent / f"{repo.name}-outside.txt"
    outside.write_text("")
    work = f"from pathlib import Path\nPath('.cache/note').read_text()\nPath({str(outside)!r}).read_text()"
    used = run(repo, work + "\nPath('rig/data.yaml').read_text()")
    assert set(used["files"]) == {"rig/data.yaml"}


def test_the_locked_packages_the_pipeline_runs_on_count_and_not_its_tools_or_its_own_version(repo):
    used = run(repo, "from pipeline import a")
    edit(repo, "uv.lock", 'version = "9.0"', 'version = "9.1"')
    edit(repo, "uv.lock", 'version = "1.0.0"', 'version = "1.1.0"')
    assert trace.changed(used) == []
    edit(repo, "uv.lock", 'version = "0.1"', 'version = "0.2"')  # a package a dependency needs
    assert trace.changed(used) == ["lock"]


def test_worker_processes_hand_back_what_they_ran_and_read(repo, monkeypatch):
    work = """
        import os
        os.environ["PIPELINE_JOBS"] = "2"
        from pipeline import parallel
        from pipeline.b import double, setup
        assert list(parallel.imap(double, [1, 2, 3], setup, ("x",))) == [2, 4, 6]
        import pipeline.b
        assert pipeline.b.SEEN == []  # the setup ran in the workers, not here
    """
    used = run(repo, work)
    assert {"double", "setup", "at_import", "<module>"} <= set(used["code"]["pipeline/b.py"])
    assert "*" in used["code"]["pipeline/parallel.py"]  # the worker imported it before it recorded
    (repo / "pipeline" / "c.py").write_text(
        "from .paths import ROOT\n\ndef read(_):\n    return (ROOT / 'rig' / 'data.yaml').read_text()\n"
    )
    more = "        from pipeline.c import read\n        list(parallel.imap(read, [1, 2]))\n"
    used = run(repo, work.rstrip(" ") + more)
    assert "rig/data.yaml" in used["files"] and "read" in used["code"]["pipeline/c.py"]


def test_each_piece_of_work_that_shares_a_worker_is_told_all_the_worker_ran_for_it(repo):
    work = """
        from pipeline import parallel, trace
        from pipeline.b import double
        with parallel.Pool(max_workers=1) as pool:
            for x in (1, 2):
                with trace.recording(callers=0) as each:
                    pool.call(double, x)
                assert "double" in trace.of(each)["code"]["pipeline/b.py"], x
    """
    run(repo, work)


def test_a_thread_that_opened_no_recording_is_recorded_with_the_work_that_is_open(repo):
    work = """
        from concurrent.futures import ThreadPoolExecutor
        from pipeline import a
        with ThreadPoolExecutor(1) as pool:
            pool.submit(a.reads).result()
    """
    used = run(repo, work)
    assert "reads" in used["code"]["pipeline/a.py"] and "rig/data.yaml" in used["files"]


def test_the_threads_of_a_pool_are_recorded_with_the_work_that_started_them_and_no_other_beside_it(monkeypatch):
    """The build writes its files in two threads, each file with a record of its own: what the threads under one of them
    ran stood in the records of the other's files too, and an edit to it made those anew."""
    monkeypatch.setattr(parallel, "jobs", lambda: 2)
    opened, done, seen = threading.Event(), threading.Event(), []

    def beside():
        with trace.recording(callers=0) as other:
            other.told = True
            opened.set()
            done.wait()
        seen.append(other.names())

    thread = threading.Thread(target=beside)
    thread.start()
    opened.wait()
    with trace.recording(callers=0) as work:
        work.told = True
        parallel.tmap(carry._alike, 2 * [{"a": {"thigh": {"flexion": 30}}}])
    done.set()
    thread.join()
    assert "_alike" in work.record()["code"]["pipeline/carry.py"]
    assert "pipeline/carry.py" not in seen[0]["code"]


def test_what_happens_aside_is_in_no_record(repo):
    used = run(repo, "from pipeline import a\nwith trace.aside():\n    a.reads()\n    a.f(1)\na.lists()")
    assert set(used["code"]["pipeline/a.py"]) == {"<module>", "lists", "ROOT="} and used["files"] == {}
    assert "g" not in used["code"]["pipeline/b.py"]


def test_the_pipelines_code_read_as_text_counts_as_all_of_that_file(repo):
    used = run(repo, "from pipeline import a\nimport inspect\ninspect.getsource(a.unused)")
    assert "*" in used["code"]["pipeline/a.py"] and used["files"] == {}
    edit(repo, "pipeline/a.py", "return x * 2", "return x * 2  # the same")
    assert trace.changed(used) == []
    edit(repo, "pipeline/a.py", "return x * 2", "return x * 4")
    assert trace.changed(used) == ["code pipeline/a.py *"]


def test_a_started_command_is_named(repo):
    used = run(repo, "import subprocess, sys\nsubprocess.run([sys.executable, '-c', 'pass'])")
    assert used["ran"] == [Path(sys.executable).name]


def test_code_that_changes_while_the_work_runs_gives_no_record(repo):
    work = """
        from pipeline import a
        from pathlib import Path
        Path("pipeline/a.py").write_text(Path("pipeline/a.py").read_text() + "\\nLATER = 1\\n")
    """
    done = run(repo, work, check=False)
    assert done.returncode and "pipeline/a.py changed while the work ran" in done.stderr


def test_work_around_other_work_whose_record_cannot_be_made_is_told_what_that_used(repo):
    work = """
        import subprocess, sys
        with trace.recording(callers=0) as inner:
            open("rig/data.yaml").read()
        subprocess.run([sys.executable, "-c", "open('rig/data.yaml', 'a').write('more: 1')"], check=True)
        try:
            trace.of(inner)
        except trace.Changed:
            pass
    """
    done = run(repo, work, check=False)
    assert done.returncode and "Changed: rig/data.yaml changed while the work ran" in done.stderr


def test_pieces_of_work_apart_in_one_process_each_record_what_they_would_in_a_process_of_their_own(repo):
    """What the first left in memory is made again (a functools cache) or counted with all that made it: what importing
    a module ran, and what `once` hands on."""
    piece = """
        with trace.recording(apart=True) as used:
            from pipeline import a, b
            shared = shared if "shared" in globals() else trace.once(a.reads)
            a.f(1), b.table(), shared()
        records.append(used.record())
    """
    script = "import json\nfrom pipeline import trace\nrecords = []\n" + 2 * textwrap.dedent(piece)
    done = subprocess.run(
        [sys.executable, "-c", script + "print(json.dumps(records))"], cwd=repo, capture_output=True, text=True
    )
    assert not done.returncode, done.stderr
    first, second = json.loads(done.stdout)
    assert set(second["code"]["pipeline/b.py"]) == {
        "<module>",
        "g",
        "table",
        "table=",
        "functools=",
        "SEEN=",
        "at_import",
    }
    assert second == first and "rig/data.yaml" in second["files"]
    edit(repo, "pipeline/a.py", "LIMIT = 3", "LIMIT = 4")
    edit(repo, "pipeline/b.py", "return 5", "return 6")
    assert trace.changed(second) == ["code pipeline/a.py LIMIT", "code pipeline/b.py at_import"]


def test_a_later_piece_of_work_is_not_recorded_on_code_that_changed_after_the_process_began(repo):
    work = """
        from pipeline import a
        a.f(1)
        with open("pipeline/a.py", "a") as code:
            code.write("LATER = 1\\n")
    """
    script = "from pipeline import trace\nwith trace.recording(apart=True):\n"
    script += textwrap.indent(textwrap.dedent(work), "    ")
    script += "\nwith trace.recording(apart=True) as used:\n    a.f(1)\nused.record()\n"
    done = subprocess.run([sys.executable, "-c", script], cwd=repo, capture_output=True, text=True)
    assert done.returncode and "pipeline/a.py changed while the work ran" in done.stderr


def kept(repo, work="made.write", output="made.txt", outer=""):
    """kept.apart in a process: (the lines it logged, the record of the process that asked)."""
    script = f"""
        from pipeline import kept
        from pipeline.paths import BUILD
        lines = []
        kept.apart("{output.split(".")[0]}", "{work}", [BUILD / "{output}"], lines.append)
        {outer}
    """
    script = "import json\nfrom pipeline import trace\nwith trace.recording() as used:\n" + textwrap.indent(
        textwrap.dedent(script), "    "
    )
    script += "\nprint(json.dumps([lines, used.record()]))\n"
    done = subprocess.run([sys.executable, "-c", script], cwd=repo, capture_output=True, text=True)
    assert not done.returncode, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


def test_kept_work_runs_again_only_when_something_it_used_has_changed(repo):
    lines, _ = kept(repo)
    assert lines[0] == "made: making it anew (never kept)" and "made it" in lines
    assert (repo / "build" / "made.txt").read_text() == "2x: 1\n"
    assert kept(repo)[0] == ["made unchanged: reusing build/made.txt"]
    edit(repo, "pipeline/made.py", "def helper():", "def helper():  # said again")
    edit(repo, "pipeline/made.py", 'str(b.table()["one"])', 'str(b.table()["one"] + 0)')  # write_other: never ran
    edit(repo, "pipeline/b.py", "return 2 * x", "return x + x")
    assert kept(repo)[0] == ["made unchanged: reusing build/made.txt"]
    edit(repo, "pipeline/made.py", "return 1", "return 2")
    assert kept(repo)[0][0] == "made: making it anew (code pipeline/made.py helper changed)"
    assert (repo / "build" / "made.txt").read_text() == "3x: 1\n"
    (repo / "rig" / "data.yaml").write_text("x: 5\n")
    assert kept(repo)[0][0] == "made: making it anew (file rig/data.yaml changed)"
    (repo / "build" / "made.txt").write_text("by hand")
    assert kept(repo)[0][0] == "made: making it anew (made.txt is not the file that was made)"


def test_work_that_several_ask_for_at_once_is_done_once(repo):
    (repo / "pipeline" / "slow.py").write_text(
        textwrap.dedent("""
            import time
            from .paths import BUILD, ROOT


            def write():
                while not (ROOT / "go").exists():
                    time.sleep(0.01)
                (BUILD / "slow.txt").write_text("done")
        """)
    )
    script = "from pipeline import kept\nfrom pipeline.paths import BUILD\n"
    script += 'kept.apart("slow", "slow.write", [BUILD / "slow.txt"], lambda line: print(line, flush=True))'
    one, other = (
        subprocess.Popen([sys.executable, "-c", script], cwd=repo, stdout=subprocess.PIPE, text=True) for _ in range(2)
    )
    try:
        said = {run: run.stdout.readline() for run in (one, other)}  # both have asked before either can end
    finally:
        (repo / "go").touch()
    rest = {run: run.communicate()[0] for run in (one, other)}
    assert one.returncode == other.returncode == 0
    makes, waits = sorted((one, other), key=lambda run: said[run].startswith("waiting"))
    assert said[makes] == "slow: making it anew (never kept)\n" and said[waits].startswith("waiting for")
    assert rest[waits] == "slow unchanged: reusing build/slow.txt\n"


def test_kept_work_records_what_memory_would_have_hidden_from_it(repo):
    """Two results made one after the other use the same table, which a process keeps once made: each is made in a
    process of its own and names it."""
    kept(repo)
    kept(repo, "made.write_other", "other.txt")
    for name in ("made.txt", "other.txt"):
        record = json.loads((repo / "build" / "kept" / f"{name.split('.')[0]}.json").read_text())["used"]
        assert "table" in record["code"]["pipeline/b.py"], name


def test_who_asks_for_kept_work_depends_on_what_it_wrote_and_not_on_how(repo):
    _, used = kept(repo)
    assert "build/made.txt" in used["files"] and "pipeline/made.py" not in used["code"]
    assert "build/kept/made.json" not in used["files"]
    edit(repo, "pipeline/made.py", "return 1", "return 2 - 1")  # another way to the same file
    lines, again = kept(repo)
    assert lines[0].startswith("made: making it anew") and trace.changed(used) == []
    assert again["files"] == used["files"]  # whether the work ran or not, the asker's record is the same
    edit(repo, "pipeline/made.py", "return 2 - 1", "return 7")
    kept(repo)
    assert trace.changed(used) == ["file build/made.txt"]


def test_a_file_that_changed_after_the_work_read_it_leaves_no_record(repo):
    work = """
        import subprocess, sys
        text = open("rig/data.yaml").read()
        subprocess.run([sys.executable, "-c", "open('rig/data.yaml', 'a').write('more: 1')"], check=True)
    """
    done = run(repo, work, check=False)
    assert done.returncode and "Changed: rig/data.yaml changed while the work ran" in done.stderr


def test_a_file_the_work_read_and_then_wrote_itself_is_recorded_as_it_left_it(repo):
    work = """
        import os
        from pathlib import Path
        text = Path("rig/data.yaml").read_text()
        Path("rig/data.yaml").write_text(text + "more: 1\\n")
        seen = Path("rig/motion/one.yaml").read_text()
        Path("rig/motion/next.yaml").write_text(seen)
        os.replace("rig/motion/next.yaml", "rig/motion/one.yaml")
    """
    used = run(repo, work)
    assert {"rig/data.yaml", "rig/motion/one.yaml"} <= set(used["files"]) and trace.changed(used) == []


def test_a_process_that_ends_inside_its_recording_ends_quietly(repo):
    script = "import logging\nfrom pipeline import trace\ntrace.recording().__enter__()\n"
    script += "logging.getLogger('x').addHandler(logging.StreamHandler())\nfrom pipeline import a\nprint(a.f(1))\n"
    done = subprocess.run([sys.executable, "-c", script], cwd=repo, capture_output=True, text=True)
    assert (done.returncode, done.stderr) == (0, "")


def test_an_import_that_looks_for_its_module_in_the_repository_is_not_a_path_asked_about(repo):
    used = run(repo, "try:\n    import nothing_of_this_name\nexcept ImportError:\n    pass\nimport colorsys")
    assert used["paths"] == {} and used["folders"] == {}


def test_the_record_of_work_inside_other_work_names_what_made_it_and_who_takes_it_counts_it_as_run():
    with trace.recording() as outer:
        outer.told = True  # leave out what this process imported before
        with trace.recording() as work:
            carry._alike({"a": {"thigh": {"flexion": 30}}})
        made = trace.of(work)
    assert {"_alike", trace.TOP} <= set(made["code"]["pipeline/carry.py"]) and not trace.changed(made)
    assert "_alike" in outer.record()["code"]["pipeline/carry.py"]  # the work around it is told

    with trace.recording() as taker:
        taker.told = True
        trace.taken(made)
    assert "_alike" in taker.record()["code"]["pipeline/carry.py"]


def test_a_recording_opened_aside_takes_what_its_own_thread_does_and_not_what_a_helper_thread_does():
    opened, done, seen = threading.Event(), threading.Event(), []

    def beside():  # as the checks outside Python run beside the checks in their thread of their own
        with trace.aside(), trace.recording(callers=0) as alone:
            alone.told = True
            opened.set()
            done.wait()
        seen.append(alone.names())

    with trace.recording() as outer:
        outer.told = True
        thread = threading.Thread(target=beside)
        thread.start()
        opened.wait()
        helper = threading.Thread(target=carry._alike, args=({"a": {"thigh": {"flexion": 30}}},))
        helper.start()
        helper.join()
        done.set()
        thread.join()
    assert "_alike" in outer.record()["code"]["pipeline/carry.py"]
    assert "pipeline/carry.py" not in seen[0]["code"]


def test_a_line_shown_for_a_warning_is_not_the_work_reading_the_pipelines_code():
    import linecache
    import warnings

    linecache.clearcache()
    with trace.recording() as used:
        used.told = True
        assert '"""' in warnings.formatwarning("shown", RuntimeWarning, carry.__file__, 1)
    assert "*" not in used.record()["code"].get("pipeline/carry.py", {})
