import ast
import io
import json
import re
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLASHES = re.compile(r"(?:^|\s)(?://|/\*)|<!--")
HASH = re.compile(r"(?:^|\s)#(?!!)")
OPENS = {
    **dict.fromkeys((".ts", ".mjs", ".js", ".svelte", ".css", ".html", ".swift", ".rs"), SLASHES),
    **dict.fromkeys((".yaml", ".yml", ".toml", ".sh"), HASH),
    ".json": re.compile(r'"\$comment"'),
}
FOR_A_TOOL = re.compile(
    r"# (?:fmt: (?:skip|off|on)|noqa: [A-Z]+\d+(?:, [A-Z]+\d+)*|type: ignore\[[\w-]+\])"
    r"|// (?:prettier-ignore|@ts-expect-error)|<!-- svelte-ignore \w+ -->"
    r"|(?:#|//|/\*|<!--) SPDX-(?:FileCopyrightText|License-Identifier): \S.*"
)
INSTEAD = (
    "This repository has no comments and no docstrings: they go stale. Delete these. Where a reader would then do the "
    "wrong thing, let the code say it: a name, an assertion, a test, a key of the configuration. The reason for a "
    "change goes into the commit message."
)
NAMES_AN_OWNER = re.compile(r"copyright|licen[cs]e|©|SPDX", re.IGNORECASE)
OF_OTHERS = (
    "But a line here names a copyright or a licence, so this may be the work of others. Do not just delete that line: "
    "CONTRIBUTING.md, 'Using the work of others', says what may come in. What may keeps its credit in the file, in the "
    "two SPDX lines given there, and in NOTICE.md."
)


def _in_python(text):
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            yield token.start[0], token.string
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            yield node.lineno, node.value.value.strip().split("\n")[0]


def _by_line(text, opens):
    for number, line in enumerate(text.splitlines(), 1):
        if comment := opens.search(line):
            yield number, line[comment.start() :].strip()


def found(text, suffix):
    if suffix not in OPENS and suffix != ".py":
        return []
    comments = _in_python(text) if suffix == ".py" else _by_line(text, OPENS[suffix])
    return [(number, comment) for number, comment in sorted(comments) if not FOR_A_TOOL.fullmatch(comment)]


def tracked():
    names = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, encoding="utf-8", check=True)
    return [path for name in names.stdout.split("\0") if name and (path := ROOT / name).is_file()]


def _edited_in_this_repository(path):
    checkout = next((folder for folder in path.parents if (folder / "tools" / "comments.py").is_file()), None)
    if checkout is None or not path.is_file():
        return []
    ignored = subprocess.run(["git", "check-ignore", "-q", path], cwd=checkout, capture_output=True).returncode != 1
    return [] if ignored else [path]


def main(args):
    if args == ["--hook"]:
        paths = _edited_in_this_repository(Path(json.load(sys.stdin)["tool_input"]["file_path"]))
    else:
        paths = [Path(name) for name in args] or tracked()
    comments = [
        (path, number, comment)
        for path in paths
        for number, comment in found(path.read_text(encoding="utf-8", errors="ignore"), path.suffix)
    ]
    if comments:
        told = [INSTEAD, OF_OTHERS] if any(NAMES_AN_OWNER.search(comment) for *_, comment in comments) else [INSTEAD]
        lines = [f"{path}:{number}: {comment}" for path, number, comment in comments]
        print(*told, *lines, sep="\n", file=sys.stderr)
    return 2 if comments else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
