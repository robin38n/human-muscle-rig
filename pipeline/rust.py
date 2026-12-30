import os
import shutil
import subprocess
from functools import cache
from pathlib import Path

RUSTC = shutil.which("rustc", path=os.pathsep.join([os.environ.get("PATH", ""), str(Path.home() / ".cargo" / "bin")]))
MISSING = """rustc is neither on the PATH nor in ~/.cargo/bin, and the pipeline needs Rust: https://rustup.rs
It links with what the system brings: on macOS `xcode-select --install`, on Linux gcc or clang,
on Windows `rustup default stable-x86_64-pc-windows-gnu`."""


@cache
def version():
    if not RUSTC:
        raise SystemExit(MISSING)
    return subprocess.run([RUSTC, "--version"], capture_output=True, text=True, check=True).stdout.strip()
