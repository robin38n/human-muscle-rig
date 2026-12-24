"""The YAML tables of rig/ and catalog/ as the pipeline reads them: by libyaml where PyYAML was built with it, which
gives the same values in a sixth of the time, and once in a process while a file stays as it is."""

import copy

import yaml

from . import trace

LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def once(read):
    """`read(path)`, asked once in a process while the file stays as it is; whoever takes it is told what it read."""
    made = trace.once(lambda path, *_: read(path))

    def take(path):
        at = path.stat()
        return made(path, at.st_mtime_ns, at.st_size)

    return take


@once
def _read(path):
    with open(path, encoding="utf-8") as file:
        return yaml.load(file, LOADER)


def read(path):
    """What a YAML file holds, for whoever asks to keep and change."""
    return copy.deepcopy(_read(path))
