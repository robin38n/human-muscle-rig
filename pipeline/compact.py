"""The compact file of a clip (DESIGN §24): its frames as JSON in the form of `bake.baked_clip`, quaternions to 5
decimals and translations to 0.1 mm, compressed with raw DEFLATE (RFC 1951, no header or checksum), which is what
Apple's `NSData.decompressed(using: .zlib)` reads."""

import json
import zlib

import numpy as np


def pack(clip):
    """Bytes of a baked clip (`bake.baked_clip`) in the compact form."""
    rounded = {
        **clip,
        "rotations": {joint: np.round(q, 5).tolist() for joint, q in clip["rotations"].items()},
        "rootTranslation": np.round(clip["rootTranslation"], 4).tolist(),
    }
    deflate = zlib.compressobj(9, zlib.DEFLATED, -15)
    return deflate.compress(json.dumps(rounded, separators=(",", ":")).encode()) + deflate.flush()


def unpack(data):
    """The baked clip a compact file holds."""
    return json.loads(zlib.decompress(data, -15))
