import json
import subprocess
import sys

import pytest

from pipeline.paths import ROOT
from tools import comments


def test_the_repository_has_no_comments():
    left = [
        f"{path.relative_to(ROOT)}:{number}: {comment}"
        for path in comments.tracked()
        for number, comment in comments.found(path.read_text(encoding="utf-8", errors="ignore"), path.suffix)
    ]
    assert not left, "\n".join([comments.INSTEAD, *left])


@pytest.mark.parametrize(
    "suffix, text",
    [
        (".py", "x = 1  # one"),
        (".py", 'def f():\n    """What f does."""\n    return 1'),
        (".py", 'x = 1\n"a note in a string"'),
        (".py", "import a  # noqa: F401  (it brings b)"),
        (".ts", "const x = 1; // one"),
        (".ts", "/** What f does. */\nexport const f = 1;"),
        (".ts", "const shader = `\n  float x; // metres\n`;"),
        (".svelte", "<!-- a list -->\n<ul></ul>"),
        (".css", "a { color: red; /* a warning */ }"),
        (".swift", "/// What f does.\nfunc f() {}"),
        (".rs", "/// What f does.\nfn f() {}"),
        (".rs", "let x = 1; // one"),
        (".yaml", "depth: 3 # metres"),
        (".sh", "# builds it\nmake"),
        (".json", '{"$comment": "one", "x": 1}'),
    ],
)
def test_a_comment_is_found_in_every_language(suffix, text):
    assert comments.found(text, suffix)


@pytest.mark.parametrize(
    "suffix, text",
    [
        (".py", "f = lambda: 1  # noqa: E731"),
        (".py", "x = [1,\n     2]  # fmt: skip"),
        (".py", 'link, colour = "https://a.b//c", "one # two"'),
        (".ts", "const x = [1, 2]; // prettier-ignore"),
        (".ts", 'const link = "https://a.b/c", half = 1 / 2;'),
        (".rs", "fn half<'a>(all: &'a [f64]) -> &'a [f64] { &all[..all.len() / 2] }"),
        (".css", "a { background: url(https://a.b/c.png) #fff; }"),
        (".yaml", 'color: "#fff"\nid: a#b'),
        (".sh", "#!/bin/sh\nmake"),
        (".ts", "// SPDX-FileCopyrightText: 2019 Jane Doe\n// SPDX-License-Identifier: MIT\nexport const x = 1;"),
        (".py", "# SPDX-License-Identifier: MIT\nx = 1"),
        (".css", "/* SPDX-License-Identifier: MIT */\na { color: red; }"),
        (".md", "<!-- shown to whoever writes a pull request -->"),
    ],
)
def test_marks_for_tools_and_signs_inside_values_are_no_comments(suffix, text):
    assert not comments.found(text, suffix)


def after_an_edit(folder, text):
    subprocess.run(["git", "init", "-q", folder], check=True)
    (folder / "tools").mkdir()
    (folder / "tools" / "comments.py").touch()
    edited = folder / "a.py"
    edited.write_text(text)
    event = json.dumps({"tool_input": {"file_path": str(edited)}})
    command = [sys.executable, ROOT / "tools" / "comments.py", "--hook"]
    return subprocess.run(command, input=event, capture_output=True, text=True)


@pytest.mark.parametrize("text, code", [("x = 1  # one\n", 2), ("x = 1\n", 0), ("half written(  # one\n", 0)])
def test_the_hook_sends_an_agent_back_that_wrote_a_comment(tmp_path, text, code):
    done = after_an_edit(tmp_path, text)
    assert done.returncode == code and ("a.py:1: # one" in done.stderr) == (code == 2)
    assert comments.OF_OTHERS not in done.stderr


def test_the_hook_does_not_have_a_licence_line_just_deleted(tmp_path):
    assert comments.OF_OTHERS in after_an_edit(tmp_path, "# Copyright 2020 Somebody, MIT licence\nx = 1\n").stderr
