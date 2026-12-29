import json
import zlib

import numpy as np


def pack(clip):
    rounded = {
        **clip,
        "rotations": {joint: np.round(q, 5).tolist() for joint, q in clip["rotations"].items()},
        "rootTranslation": np.round(clip["rootTranslation"], 4).tolist(),
    }
    deflate = zlib.compressobj(9, zlib.DEFLATED, -15)
    return deflate.compress(json.dumps(rounded, separators=(",", ":")).encode()) + deflate.flush()


def unpack(data):
    return json.loads(zlib.decompress(data, -15))
