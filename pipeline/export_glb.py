"""Write the model as a binary glTF 2.0 file (GLB), byte for byte reproducible.

One skinned mesh with a primitive per layer, one skin, one animation per clip and the default
palette as the only texture. Nothing in here depends on Blender.
"""

import io
import json
import struct

import numpy as np
from PIL import Image

from . import model as model_module

FLOAT, UBYTE, USHORT, UINT = 5126, 5121, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
LINEAR, CLAMP = 9729, 33071
LAYER_PRIM = {"muscles": "Muscles", "bones": "Bones", "connective": "Connective", "shell": "Shell", "body": "Body"}
SHORT_INDICES = 65_536  # a primitive with fewer vertices takes 16-bit indices (65,535 itself is primitive restart)


class _Buffer:
    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []

    def view(self, raw, target=None):
        while len(self.data) % 4:
            self.data.append(0)
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        if target:
            view["target"] = target
        self.data += raw
        self.views.append(view)
        return len(self.views) - 1

    def accessor(self, array, component, kind, target=None, bounds=False, normalized=False):
        array = np.ascontiguousarray(array)
        accessor = {
            "bufferView": self.view(array.tobytes(), target),
            "componentType": component,
            "count": len(array),
            "type": kind,
        }
        if normalized:
            accessor["normalized"] = True
        if bounds:
            flat = array.reshape(len(array), -1)
            accessor["min"] = [float(v) for v in flat.min(0)]
            accessor["max"] = [float(v) for v in flat.max(0)]
        self.accessors.append(accessor)
        return len(self.accessors) - 1


def palette_png(image):
    out = io.BytesIO()
    Image.fromarray(image, "RGBA").save(out, format="PNG", optimize=False, compress_level=9)
    return out.getvalue()


def write(path, m, clips, info, double_sided=False):
    """Write the GLB.

    clips: [{"name", "times", "rotations" (F, J, 4), "root_translation" (F, 3)}]; info: asset metadata.
    `double_sided` marks the materials double-sided (the lighter model).
    """
    sk = m.skeleton
    buf = _Buffer()
    n_joints = len(sk.names)

    # nodes: joints first (same order as the skeleton), then the skinned mesh
    nodes = []
    for j, name in enumerate(sk.names):
        node = {"name": name, "translation": [float(v) for v in sk.offsets[j]]}
        children = [c for c, parent in enumerate(sk.parents) if parent == j]
        if children:
            node["children"] = children
        nodes.append(node)
    mesh_node = len(nodes)
    nodes.append({"name": info["name"], "mesh": 0, "skin": 0})

    primitives, materials = [], []
    joint_type = UBYTE if n_joints <= 256 else USHORT
    for name, layer in m.layers.items():
        attributes = {
            "POSITION": buf.accessor(layer.V.astype("<f4"), FLOAT, "VEC3", ARRAY_BUFFER, bounds=True),
            "NORMAL": buf.accessor(layer.N.astype("<f4"), FLOAT, "VEC3", ARRAY_BUFFER),
            "TEXCOORD_0": buf.accessor(layer.UV.astype("<f4"), FLOAT, "VEC2", ARRAY_BUFFER),
            "JOINTS_0": buf.accessor(
                layer.joints.astype("u1" if joint_type == UBYTE else "<u2"), joint_type, "VEC4", ARRAY_BUFFER
            ),
            "WEIGHTS_0": buf.accessor(layer.weights.astype("<f4"), FLOAT, "VEC4", ARRAY_BUFFER),
        }
        short = len(layer.V) < SHORT_INDICES
        indices = layer.F.astype("<u2" if short else "<u4").reshape(-1)
        primitives.append(
            {
                "attributes": attributes,
                "indices": buf.accessor(indices, USHORT if short else UINT, "SCALAR", ELEMENT_ARRAY_BUFFER),
                "material": len(materials),
                "extras": {"layer": name},
            }
        )
        materials.append(
            {
                "name": name,
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.8,
                },
                **({"doubleSided": True} if double_sided else {}),
            }
        )

    inverse_bind = np.tile(np.eye(4, dtype="<f4"), (n_joints, 1, 1))
    inverse_bind[:, 3, :3] = -sk.positions  # column-major storage: translation in the last row of the array
    skin = {
        "joints": list(range(n_joints)),
        "skeleton": 0,
        "inverseBindMatrices": buf.accessor(inverse_bind, FLOAT, "MAT4"),
    }

    animations = []
    for clip in clips:
        times = buf.accessor(clip["times"].astype("<f4"), FLOAT, "SCALAR", bounds=True)
        samplers, channels = [], []

        def add(node, target_path, values, kind, times=times, samplers=samplers, channels=channels):
            samplers.append(
                {"input": times, "output": buf.accessor(values.astype("<f4"), FLOAT, kind), "interpolation": "LINEAR"}
            )
            channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": target_path}})

        # every clip keys every joint, so playing it never depends on what was played before
        for j in range(n_joints):
            add(j, "rotation", clip["rotations"][:, j], "VEC4")
        add(0, "translation", sk.offsets[0] + clip["root_translation"], "VEC3")
        animations.append({"name": clip["name"], "samplers": samplers, "channels": channels})

    image_view = buf.view(palette_png(model_module.palette_image()))
    gltf = {
        "asset": {
            "version": "2.0",
            "generator": f"{info['name']} pipeline",
            "copyright": info["copyright"],
            "extras": {"license": info["license"], "attribution": info["attribution"], "version": info["version"]},
        },
        "scene": 0,
        "scenes": [{"name": info["name"], "nodes": [0, mesh_node]}],
        "nodes": nodes,
        "meshes": [{"name": info["name"], "primitives": primitives}],
        "skins": [skin],
        "materials": materials,
        "textures": [{"sampler": 0, "source": 0, "name": "palette"}],
        "samplers": [{"magFilter": LINEAR, "minFilter": LINEAR, "wrapS": CLAMP, "wrapT": CLAMP}],
        "images": [{"name": "palette", "bufferView": image_view, "mimeType": "image/png"}],
        "animations": animations,
        "bufferViews": buf.views,
        "accessors": buf.accessors,
        "buffers": [{"byteLength": 0}],
    }
    if not animations:
        del gltf["animations"]
    return _save(path, gltf, buf)


def _save(path, gltf, buf):
    """Write the JSON and the binary buffer as one GLB; returns its size."""
    while len(buf.data) % 4:
        buf.data.append(0)
    gltf["buffers"][0]["byteLength"] = len(buf.data)
    text = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(buf.data)))
        f.write(struct.pack("<I4s", len(text), b"JSON") + text)
        f.write(struct.pack("<I4s", len(buf.data), b"BIN\x00") + bytes(buf.data))
    return len(text) + len(buf.data) + 28


def linear(srgb):
    """Linear 0-1 values of sRGB colour components given as 0-255."""
    c = np.asarray(srgb, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def write_static(path, name, meshes, srgb, info):
    """Write static meshes as a GLB: a node `name` holding one node per mesh, all of one plain colour.

    meshes: [{"name", "at" (translation of its node), "V", "F", "N"}]; srgb: the colour, 0-255.
    """
    buf = _Buffer()
    nodes = [{"name": name, **({"children": list(range(1, len(meshes) + 1))} if meshes else {})}]
    gltf_meshes = []
    for i, mesh in enumerate(meshes):
        attributes = {
            "POSITION": buf.accessor(mesh["V"].astype("<f4"), FLOAT, "VEC3", ARRAY_BUFFER, bounds=True),
            "NORMAL": buf.accessor(mesh["N"].astype("<f4"), FLOAT, "VEC3", ARRAY_BUFFER),
        }
        indices = buf.accessor(mesh["F"].astype("<u4").reshape(-1), UINT, "SCALAR", ELEMENT_ARRAY_BUFFER)
        gltf_meshes.append(
            {"name": mesh["name"], "primitives": [{"attributes": attributes, "indices": indices, "material": 0}]}
        )
        nodes.append({"name": mesh["name"], "mesh": i, "translation": [float(v) for v in mesh["at"]]})
    gltf = {
        "asset": {
            "version": "2.0",
            "generator": f"{info['name']} pipeline",
            "copyright": info["copyright"],
            "extras": {"license": info["license"], "attribution": info["attribution"], "version": info["version"]},
        },
        "scene": 0,
        "scenes": [{"name": name, "nodes": [0]}],
        "nodes": nodes,
        "meshes": gltf_meshes,
        "materials": [
            {
                "name": "prop",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [*(round(float(v), 6) for v in linear(srgb)), 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.8,
                },
            }
        ],
        "bufferViews": buf.views,
        "accessors": buf.accessors,
        "buffers": [{"byteLength": 0}],
    }
    return _save(path, gltf, buf)
