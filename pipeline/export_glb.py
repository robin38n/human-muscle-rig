"""Write the model as a binary glTF 2.0 file (GLB), byte for byte reproducible.

One skinned mesh with a primitive per layer, a mesh of its own for each part that has shapes (forms.py) as morph
targets, one skeleton for all, one animation per clip and the default palette as the only texture.
"""

import io
import json
import struct

import numpy as np
from PIL import Image

from . import model as model_module
from . import pack, reduce

FLOAT, UBYTE, USHORT, UINT = 5126, 5121, 5123, 5125
BYTE, SHORT = 5120, 5122
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
LINEAR, CLAMP = 9729, 33071
LAYER_PRIM = {"muscles": "Muscles", "bones": "Bones", "connective": "Connective", "shell": "Shell", "body": "Body",
              "face_muscles": "FaceMuscles", "face_bones": "FaceBones", "face_connective": "FaceConnective",
              "face_shell": "FaceShell"}  # fmt: skip


def prim(name):
    """The name of a layer or part as a prim of the USDZ."""
    return LAYER_PRIM.get(name) or "".join(word.capitalize() for word in name.split("_"))


BOTH_SIDES = {"body"}  # drawn from both sides: a deep fold shows the inside of the lighter model's one surface
SHORT_INDICES = 65_536  # a primitive with fewer vertices takes 16-bit indices (65,535 itself is primitive restart)
ROUGHNESS, METALLIC = 0.8, 0.0  # of the body's materials, in every format


class _Buffer:
    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []
        self.pool = bytearray()
        self.pooled_accessors = []
        self.made = {}

    def view(self, raw, target=None):
        while len(self.data) % 4:
            self.data.append(0)
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        if target:
            view["target"] = target
        self.data += raw
        self.views.append(view)
        return len(self.views) - 1

    def accessor(self, array, component, kind, target=None, bounds=False):
        array = np.ascontiguousarray(array)
        accessor = {
            "bufferView": self.view(array.tobytes(), target),
            "componentType": component,
            "count": len(array),
            "type": kind,
        }
        if bounds:
            flat = array.reshape(len(array), -1)
            accessor["min"] = [float(v) for v in flat.min(0)]
            accessor["max"] = [float(v) for v in flat.max(0)]
        self.accessors.append(accessor)
        return len(self.accessors) - 1

    def normalized(self, array, component, kind):
        index = self.accessor(array, component, kind, ARRAY_BUFFER)
        self.accessors[index]["normalized"] = True
        if kind == "VEC3":  # vertex attributes start on four-byte boundaries
            self.views[-1]["byteStride"] = array.strides[0]
        return index

    def sparse(self, values, count, indices, bounds=False):
        """A move or a turn, zero except at the same points for both. Bounds are of the integers as stored."""
        accessor = {"componentType": SHORT, "normalized": True, "count": count, "type": "VEC3"}
        if len(values):
            accessor["sparse"] = {
                "count": len(values),
                "indices": indices,
                "values": {"bufferView": self.view(values.tobytes())},
            }
        if bounds:
            extra = {"initial": 0} if len(values) < count else {}
            accessor["min"] = values.min(0, **extra).tolist()
            accessor["max"] = values.max(0, **extra).tolist()
        self.accessors.append(accessor)
        return len(self.accessors) - 1

    def pooled(self, array, component, kind, bounds=False):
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


def _targets(buf, layer):
    """The morph targets of a part: each shape's moves of the points and turns of the normals."""
    out = []
    for moves in layer.shapes.transpose(1, 0, 2):
        some = np.flatnonzero(moves.any(axis=1))
        indices = None
        if len(some):
            short = some[-1] < SHORT_INDICES - 1
            indices = {"componentType": USHORT if short else UINT,
                       "bufferView": buf.view(some.astype("<u2" if short else "<u4").tobytes())}  # fmt: skip
        points = np.rint(moves[some, :3] * (32767 * pack.UNITS)).astype("<i2")
        normals = np.rint(moves[some, 3:] * 32767).astype("<i2")
        out.append({"POSITION": buf.sparse(points, len(moves), indices, bounds=True),
                    "NORMAL": buf.sparse(normals, len(moves), indices)})  # fmt: skip
    return out


def _weights(layer, sk):
    """Round to 16 bits, giving the last units to the largest remainders so the sum stays exactly one."""
    weights = layer.weights
    scaled = weights.astype(float) * 65535
    counts = scaled.astype("<u2")
    order = np.argsort(np.argsort(counts - scaled, axis=1), axis=1)
    counts += order < 65535 - counts.sum(axis=1, keepdims=True)
    # A small change of weight can still move a point a long way if the joint is far from it.
    reach = np.linalg.norm(layer.V[:, None] - sk.positions[layer.joints], axis=2)
    if (reach * np.abs(counts / 65535 - weights)).sum(1).max() > 1e-5:
        return weights
    return counts


def _normals(buf, layer):
    # Where several shapes turn a normal almost back on itself, the direction needs the finer steps.
    limb = layer.shapes is not None
    normals = np.zeros((len(layer.N), 4), "<i2" if limb else "i1")
    normals[:, :3] = np.rint(layer.N * (32767 if limb else 127))
    return buf.normalized(normals, SHORT if limb else BYTE, "VEC3")


def _animation(buf, sk, clip, shaped=()):
    """One animation: every joint is keyed, so playing a clip never depends on what was played before, but only
    at the frames its rotation needs (reduce.py): a joint that stays where it is has one key. Arrays that repeat
    (the times of channels with the same keys, the rotation of every joint at rest) are written once, and a sampler
    that repeats serves all its channels. `shaped`: (node, forms) of the parts with shapes, which are keyed in step."""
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
    for node, forms in shaped:
        share = forms.of_rotations(clip["rotations"])
        keys = reduce.value_keys(share)
        index = sampler(times[keys], share[keys].reshape(-1), "SCALAR")
        channels.append({"sampler": index, "target": {"node": node, "path": "weights"}})
    return {"name": clip["name"], "samplers": samplers, "channels": channels}


def palette_png(image):
    out = io.BytesIO()
    Image.fromarray(image, "RGBA").save(out, format="PNG", optimize=False, compress_level=9)
    return out.getvalue()


def _asset(info):
    return {
        "version": "2.0",
        "generator": f"{info['name']} pipeline",
        "copyright": info["copyright"],
        "extras": {"license": info["license"], "attribution": info["attribution"], "version": info["version"]},
    }


def write(path, m, clips, info):
    """Write the GLB.

    clips: [{"name", "times", "rotations" (F, J, 4), "root_translation" (F, 3)}]; info: asset metadata.
    """
    m = pack.scaled(m)
    sk = m.skeleton
    buf = _Buffer()
    n_joints = len(sk.names)

    nodes = []
    for j, name in enumerate(sk.names):
        node = {"name": name, "translation": [float(v) for v in sk.offsets[j]]}
        children = [c for c, parent in enumerate(sk.parents) if parent == j]
        if children:
            node["children"] = children
        nodes.append(node)
    mesh_node = len(nodes)
    nodes.append({"name": info["name"], "mesh": 0, "skin": 0})

    primitives, materials, beside, shaped = [], [], [], []
    surfaces, binds = {}, [(1, False)]  # units per metre and reflection of each skin, the figure's own first
    quantized = any(layer.shapes is not None for layer in m.layers.values())

    joint_type = UBYTE if n_joints <= 256 else USHORT
    for name, layer in m.layers.items():
        surface, reflected = pack.bind_space(layer, m.layers)
        units = pack.UNITS if layer.shapes is not None else 1
        if surface.name not in surfaces:
            surfaces[surface.name] = (
                buf.accessor((surface.V * units).astype("<f4"), FLOAT, "VEC3", ARRAY_BUFFER, bounds=True),
                _normals(buf, surface)
                if quantized
                else buf.accessor(surface.N.astype("<f4"), FLOAT, "VEC3", ARRAY_BUFFER),
                _targets(buf, surface) if surface.shapes is not None else None,
            )
        position, normal, targets = surfaces[surface.name]
        weights = _weights(layer, sk) if quantized else layer.weights
        shorts = weights.dtype == np.uint16
        joints = np.where(weights, layer.joints, 0) if shorts else layer.joints
        attributes = {
            "POSITION": position,
            "NORMAL": normal,
            "TEXCOORD_0": buf.accessor(layer.UV.astype("<f4"), FLOAT, "VEC2", ARRAY_BUFFER),
            "JOINTS_0": buf.accessor(
                joints.astype("u1" if joint_type == UBYTE else "<u2"), joint_type, "VEC4", ARRAY_BUFFER
            ),
            "WEIGHTS_0": buf.normalized(weights, USHORT, "VEC4")
            if shorts
            else buf.accessor(weights.astype("<f4"), FLOAT, "VEC4", ARRAY_BUFFER),
        }
        short = len(layer.V) < SHORT_INDICES
        indices = layer.F.astype("<u2" if short else "<u4").reshape(-1)
        primitive = {
            "attributes": attributes,
            "indices": buf.accessor(indices, USHORT if short else UINT, "SCALAR", ELEMENT_ARRAY_BUFFER),
            "material": len(materials),
            "extras": {"layer": name},
        }
        if layer.shapes is None:
            primitives.append(primitive)
        else:  # its targets are for it alone, and all primitives of a mesh have the same ones
            primitive |= {"targets": targets, "extras": {"layer": pack.layer_of(name) or name}}
            shaped.append((len(nodes), layer.drive))
            if (units, reflected) not in binds:
                binds.append((units, reflected))
            nodes.append({"name": name, "mesh": 1 + len(beside), "skin": binds.index((units, reflected))})
            beside.append({"name": name, "primitives": [primitive], "weights": [0.0] * layer.shapes.shape[1],
                           "extras": {"targetNames": layer.drive.names}})  # fmt: skip
        materials.append(
            {
                "name": name,
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": METALLIC,
                    "roughnessFactor": ROUGHNESS,
                },
                **({"doubleSided": True} if name in BOTH_SIDES else {}),
            }
        )

    skins = []
    for units, reflected in binds:  # a skinned node's transform places nothing: these take its points to joint space
        inverse = np.tile(np.eye(4, dtype="<f4"), (n_joints, 1, 1))
        inverse[:, :3, :3] /= units
        if reflected:
            inverse[:, 0, 0] *= -1
        inverse[:, 3, :3] = -sk.positions  # column-major storage: translation in the last row of the array
        skins.append({"joints": list(range(n_joints)), "skeleton": 0,
                      "inverseBindMatrices": buf.accessor(inverse, FLOAT, "MAT4")})  # fmt: skip

    animations = [_animation(buf, sk, clip, shaped) for clip in clips]
    buf.flush()

    image_view = buf.view(palette_png(model_module.palette_image()))
    gltf = {
        "asset": _asset(info),
        "scene": 0,
        "scenes": [{"name": info["name"], "nodes": [0, *range(mesh_node, len(nodes))]}],
        "nodes": nodes,
        "meshes": [{"name": info["name"], "primitives": primitives}, *beside],
        "skins": skins,
        "materials": materials,
        "textures": [{"sampler": 0, "source": 0, "name": "palette"}],
        "samplers": [{"magFilter": LINEAR, "minFilter": LINEAR, "wrapS": CLAMP, "wrapT": CLAMP}],
        "images": [{"name": "palette", "bufferView": image_view, "mimeType": "image/png"}],
        "animations": animations,
        "bufferViews": buf.views,
        "accessors": buf.accessors,
        "buffers": [{"byteLength": 0}],
    }
    if shaped:
        gltf["extensionsUsed"] = gltf["extensionsRequired"] = ["KHR_mesh_quantization"]
    if not animations:
        del gltf["animations"]
    return _save(path, gltf, buf)


def _save(path, gltf, buf):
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
    c = np.asarray(srgb, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def write_static(path, name, meshes, materials, info):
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
        "asset": _asset(info),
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
