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
from . import pose, reduce

FLOAT, UBYTE, USHORT, UINT = 5126, 5121, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
LINEAR, CLAMP = 9729, 33071
LAYER_PRIM = {"muscles": "Muscles", "bones": "Bones", "connective": "Connective", "shell": "Shell", "fat": "Fat",
              "skin": "Skin", "hair": "Hair", "head_skin": "HeadSkin", "body": "Body", "face_muscles": "FaceMuscles",
              "face_bones": "FaceBones", "face_connective": "FaceConnective", "face_shell": "FaceShell"}  # fmt: skip
# drawn from both sides: a deep fold shows the inside of the lighter model's one surface, and of the skin
BOTH_SIDES = {"body", "fat", "skin", "hair", "head_skin"}
NOTHING = np.zeros(0, np.uint32), np.zeros((0, 3)), np.zeros((0, 3))  # what a morph does to a part without morphs
SHORT_INDICES = 65_536  # a primitive with fewer vertices takes 16-bit indices (65,535 itself is primitive restart)


class _Buffer:
    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []
        self.pool = bytearray()  # the animations' arrays, one buffer view (`pooled`)
        self.pooled_accessors = []
        self.made = {}  # accessors written once for arrays that repeat: (bytes, type) -> accessor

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

    def sparse(self, count, points, values):
        """An accessor of `count` vectors that are nothing but at `points`, in their order."""
        if not len(points):  # the format asks for one
            points, values = np.zeros(1, np.uint32), np.zeros((1, 3))
        values = np.ascontiguousarray(values, "<f4")
        ends = np.concatenate([values, np.zeros((int(len(points) < count), 3))])  # the others count as well
        self.accessors.append({
            "componentType": FLOAT, "count": count, "type": "VEC3",
            "min": [float(v) for v in ends.min(0)], "max": [float(v) for v in ends.max(0)],
            "sparse": {
                "count": len(points),
                "indices": {"bufferView": self.view(points.astype("<u4").tobytes()), "componentType": UINT},
                "values": {"bufferView": self.view(values.tobytes())},
            },
        })  # fmt: skip
        return len(self.accessors) - 1

    def pooled(self, array, component, kind, bounds=False):
        """An accessor into one buffer view shared by all of them (`flush` writes it): many small arrays cost no
        buffer view each."""
        array = np.ascontiguousarray(array)
        accessor = {"bufferView": None, "byteOffset": len(self.pool), "componentType": component, "count": len(array),
                    "type": kind}  # fmt: skip
        self.pool += array.tobytes()
        if bounds:
            flat = array.reshape(len(array), -1)
            accessor["min"] = [float(v) for v in flat.min(0)]
            accessor["max"] = [float(v) for v in flat.max(0)]
        self.accessors.append(accessor)
        self.pooled_accessors.append(accessor)
        return len(self.accessors) - 1

    def flush(self):
        if self.pool:
            view = self.view(bytes(self.pool))
            for accessor in self.pooled_accessors:
                accessor["bufferView"] = view


def _animation(buf, sk, clip, morphs, mesh):
    """One animation: every joint is keyed, so playing a clip never depends on what was played before, but only
    at the frames its rotation needs (reduce.py): a joint that stays where it is has one key. Arrays that repeat
    (the times of channels with the same keys, the rotation of every joint at rest) are written once, and a sampler
    that repeats serves all its channels. What the poses take of the `morphs` goes to the node `mesh`, every frame."""
    times, samplers, channels, found = clip["times"], [], [], {}

    def sampler(key_times, values, kind):
        arrays = []
        for array, component, bounds in (
            (key_times.astype("<f4"), "SCALAR", True),
            (values.astype("<f4"), kind, False),
        ):
            key = (array.tobytes(), component)
            if key not in buf.made:
                buf.made[key] = buf.pooled(array, FLOAT, component, bounds)
            arrays.append(buf.made[key])
        if tuple(arrays) not in found:
            samplers.append({"input": arrays[0], "output": arrays[1], "interpolation": "LINEAR"})
            found[tuple(arrays)] = len(samplers) - 1
        return found[tuple(arrays)]

    for j in range(len(sk.names)):
        keys = reduce.rotation_keys(clip["rotations"][:, j])
        index = sampler(times[keys], reduce.continuous(clip["rotations"][keys, j]), "VEC4")
        channels.append({"sampler": index, "target": {"node": j, "path": "rotation"}})
    keys = reduce.translation_keys(clip["root_translation"])
    index = sampler(times[keys], sk.offsets[0] + clip["root_translation"][keys], "VEC3")
    channels.append({"sampler": index, "target": {"node": 0, "path": "translation"}})
    if morphs:
        index = sampler(times, pose.clip_weights(sk, clip, morphs).reshape(-1), "SCALAR")
        channels.append({"sampler": index, "target": {"node": mesh, "path": "weights"}})
    return {"name": clip["name"], "samplers": samplers, "channels": channels}


def palette_png(image):
    out = io.BytesIO()
    Image.fromarray(image, "RGBA").save(out, format="PNG", optimize=False, compress_level=9)
    return out.getvalue()


def write(path, m, clips, info):
    """Write the GLB.

    clips: [{"name", "times", "rotations" (F, J, 4), "root_translation" (F, 3)}]; info: asset metadata.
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
        # all parts of a mesh have the same targets: those of a layer without morphs do nothing
        targets = [
            {"POSITION": buf.sparse(len(layer.V), morph.points, morph.moves),
             "NORMAL": buf.sparse(len(layer.V), morph.points, morph.turns)}
            for morph in layer.morphs or [model_module.Morph(morph.name, morph.rule, *NOTHING) for morph in m.morphs]
        ]  # fmt: skip
        primitives.append(
            {
                "attributes": attributes,
                "indices": buf.accessor(indices, USHORT if short else UINT, "SCALAR", ELEMENT_ARRAY_BUFFER),
                "material": len(materials),
                "extras": {"layer": name},
                **({"targets": targets} if targets else {}),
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
                **({"doubleSided": True} if name in BOTH_SIDES else {}),
            }
        )

    inverse_bind = np.tile(np.eye(4, dtype="<f4"), (n_joints, 1, 1))
    inverse_bind[:, 3, :3] = -sk.positions  # column-major storage: translation in the last row of the array
    skin = {
        "joints": list(range(n_joints)),
        "skeleton": 0,
        "inverseBindMatrices": buf.accessor(inverse_bind, FLOAT, "MAT4"),
    }

    animations = [_animation(buf, sk, clip, m.morphs, mesh_node) for clip in clips]
    buf.flush()
    mesh, morphs = {"name": info["name"], "primitives": primitives}, m.morphs
    if morphs:
        mesh |= {"weights": [0.0] * len(morphs), "extras": {"targetNames": [morph.name for morph in morphs]}}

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
        "meshes": [mesh],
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


def write_static(path, name, meshes, materials, info):
    """Write static meshes as a GLB: a node `name` holding one node per mesh, a primitive for each of its surfaces.

    meshes: [{"name", "at" (translation of its node), "surfaces": [(V, F, N, material)]}], or in place of the surfaces
    `children`, meshes of the same form whose nodes hang under that node; materials: `props.materials()`, of which the
    file lists those it uses by their names.
    """
    buf = _Buffer()
    nodes = [{"name": name}]
    gltf_meshes, used = [], []

    def primitive(V, F, N, material):
        if material not in used:
            used.append(material)
        attributes = {
            "POSITION": buf.accessor(V.astype("<f4"), FLOAT, "VEC3", ARRAY_BUFFER, bounds=True),
            "NORMAL": buf.accessor(N.astype("<f4"), FLOAT, "VEC3", ARRAY_BUFFER),
        }
        short = len(V) < SHORT_INDICES
        indices = F.astype("<u2" if short else "<u4").reshape(-1)
        faces = buf.accessor(indices, USHORT if short else UINT, "SCALAR", ELEMENT_ARRAY_BUFFER)
        return {"attributes": attributes, "indices": faces, "material": used.index(material)}

    def add(mesh, parent):
        node = {"name": mesh["name"], "translation": [float(v) for v in mesh["at"]]}
        nodes[parent].setdefault("children", []).append(len(nodes))
        nodes.append(node)
        if "children" in mesh:
            here = len(nodes) - 1
            for child in mesh["children"]:
                add(child, here)
            return
        gltf_meshes.append({"name": mesh["name"], "primitives": [primitive(*s) for s in mesh["surfaces"]]})
        node["mesh"] = len(gltf_meshes) - 1

    for mesh in meshes:
        add(mesh, 0)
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
                "name": material,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [*(round(float(v), 6) for v in linear(materials[material]["color"])), 1.0],
                    "metallicFactor": materials[material]["metalness"],
                    "roughnessFactor": materials[material]["roughness"],
                },
            }
            for material in used
        ],
        "bufferViews": buf.views,
        "accessors": buf.accessors,
        "buffers": [{"byteLength": 0}],
    }
    return _save(path, gltf, buf)
