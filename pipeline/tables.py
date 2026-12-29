import copy

import yaml

from . import trace

LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def once(read):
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
    return copy.deepcopy(_read(path))
