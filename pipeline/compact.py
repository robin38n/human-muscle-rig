import json
import zlib

import numpy as np

from . import jsontext


def pack(clip):
    rounded = {
        **clip,
        "rotations": {joint: np.round(q, 5) for joint, q in clip["rotations"].items()},
        "rootTranslation": np.round(clip["rootTranslation"], 4),
    }
    deflate = zlib.compressobj(9, zlib.DEFLATED, -15)
    return deflate.compress(jsontext.dumps(rounded, (",", ":")).encode()) + deflate.flush()


def unpack(data):
    return json.loads(zlib.decompress(data, -15))
