import math
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

from . import blender, meshops, native, parallel, trace


def _to_blender(points):
    p = np.asarray(points, dtype=np.float32)
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], axis=1)


def _from_blender(points):
    p = np.asarray(points, dtype=np.float64)
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1)


def _edges(F):
    shares = 8 if len(F) >= 1000 else 1
    F = np.ascontiguousarray(F, np.int64)
    ends, begins = np.empty((F.size, 2), np.int64), np.empty(F.shape, np.int64)
    return ends[: native.compiled("edges")(F, shares, ends, begins)], begins


def _put(me, name, kind, domain, values):
    held = me.attributes.get(name) or me.attributes.new(name, kind, domain)
    held.data.foreach_set("value", np.ascontiguousarray(values, np.int32).ravel())


def _new_mesh(name, V, F, ordered=True):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", np.ascontiguousarray(V, dtype=np.float32).ravel())
    me.loops.add(len(F) * 3)
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, len(F) * 3, 3, dtype=np.uint32))
    _put(me, ".corner_vert", "INT", "CORNER", F)
    if ordered:
        edges, begins = _edges(F)
        me.edges.add(len(edges))
        _put(me, ".edge_verts", "INT32_2D", "EDGE", edges)
        _put(me, ".corner_edge", "INT", "CORNER", begins)
    me.update(calc_edges=not ordered)
    return me


def _read_mesh(me):
    V = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", V)
    me.calc_loop_triangles()
    F = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", F)
    return V.reshape(-1, 3).astype(np.float64), F.reshape(-1, 3).astype(np.int64)


def collapsed(V, F, ratio, part=None, clean=None):
    import bmesh

    me = _new_mesh("decimate", V, F)
    ob = bpy.data.objects.new("decimate", me)
    bpy.context.scene.collection.objects.link(ob)
    mod = ob.modifiers.new("decimate", "DECIMATE")
    mod.ratio = ratio
    if part is not None:
        ob.vertex_groups.new(name="part").add(np.flatnonzero(part).tolist(), 1.0, "REPLACE")
        mod.vertex_group, mod.use_symmetry, mod.symmetry_axis = "part", True, "X"
    evaluated = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    out = evaluated.to_mesh()
    if clean is not None:
        bm = bmesh.new()
        bm.from_mesh(out)
        clean(bm)
        out = bpy.data.meshes.new("cleaned")
        bm.to_mesh(out)
        bm.free()
    V, F = _read_mesh(out)
    evaluated.to_mesh_clear()
    bpy.data.objects.remove(ob)
    for item in (me,) if clean is None else (me, out):
        bpy.data.meshes.remove(item)
    return V, F


def decimate(V, F, target_faces, merge=0.0004):
    import bmesh

    if len(F) <= target_faces:
        return V, F

    def without_slivers(bm):
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge)
        bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=merge / 4)
        bmesh.ops.triangulate(bm, faces=bm.faces)

    V, F = collapsed(V, F, target_faces / len(F), clean=without_slivers)
    return meshops.compact(V, F[meshops.face_areas(V, F) > 1e-12])


def filled(V, F):
    import bmesh

    me, bm = _new_mesh("filled", _to_blender(V), F), bmesh.new()
    bm.from_mesh(me)
    rim = [edge for edge in bm.edges if edge.is_boundary]
    bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=rim, normal=(1.0, 0.0, 0.0))
    bm.to_mesh(me)
    bm.free()
    F = _read_mesh(me)[1]
    bpy.data.meshes.remove(me)
    return F


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


@trace.once
def _begin_cycles_session():
    reset_scene()
    render = bpy.context.scene.render
    render.engine = "CYCLES"
    render.use_persistent_data = True


def _empty_scene():
    _begin_cycles_session()
    scene = bpy.context.scene
    shown = (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras, bpy.data.worlds)
    bpy.data.batch_remove([thing for kind in shown for thing in kind])
    return scene


def _on_card():
    way = blender.card()
    if way is None:
        return False
    cycles = bpy.context.preferences.addons["cycles"].preferences
    cycles.compute_device_type = way
    cycles.get_devices()
    for device in cycles.devices:
        device.use = device.type == way
    return cycles.has_active_device()


def ready():
    corner = {"V": np.eye(3), "F": np.array([[0, 1, 2]]), "color": np.ones((3, 3))}
    with tempfile.TemporaryDirectory() as folder:
        render([corner], Path(folder) / "ready.png", 0, 0, (0, 0, 0), 1.0, (16, 16))


def render(
    layers, path, azimuth, elevation, center, height, resolution, samples=None, background=(0.949, 0.949, 0.957)
):
    scene = _empty_scene()
    for i, layer in enumerate(layers):
        if not len(layer["F"]):
            continue
        me = _new_mesh(f"layer{i}", _to_blender(layer["V"]), layer["F"], ordered=False)
        me.shade_smooth()
        colors = np.concatenate(
            [np.asarray(layer["color"], dtype=np.float32), np.ones((len(layer["V"]), 1), np.float32)], axis=1
        )
        attribute = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        attribute.data.foreach_set("color", (colors ** np.array([2.2, 2.2, 2.2, 1.0], np.float32)).ravel())
        mat = bpy.data.materials.new(f"layer{i}")
        mat.use_nodes = True
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        bsdf = nodes["Principled BSDF"]
        attr = nodes.new("ShaderNodeVertexColor")
        attr.layer_name = "Col"
        links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.8
        alpha = layer.get("alpha", 1.0)
        bsdf.inputs["Alpha"].default_value = alpha
        if alpha < 1.0:
            light_path = nodes.new("ShaderNodeLightPath")
            first = nodes.new("ShaderNodeMath")
            first.operation = "LESS_THAN"
            first.inputs[1].default_value = 0.5
            links.new(light_path.outputs["Transparent Depth"], first.inputs[0])
            veil = nodes.new("ShaderNodeMath")
            veil.operation = "MULTIPLY"
            veil.inputs[1].default_value = alpha
            links.new(first.outputs[0], veil.inputs[0])
            links.new(veil.outputs[0], bsdf.inputs["Alpha"])
        me.materials.append(mat)
        scene.collection.objects.link(bpy.data.objects.new(f"layer{i}", me))
    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (*(c**2.2 for c in background), 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 2.2
    sun.data.angle = math.radians(25)
    scene.collection.objects.link(sun)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.type = "ORTHO"
    veiled = any(layer.get("alpha", 1.0) < 1.0 for layer in layers)
    enough, scene.cycles.denoising_prefilter = (12, "ACCURATE") if veiled else (16, "NONE")
    scene.cycles.samples = samples or enough
    scene.cycles.use_denoising = True
    card = _on_card()
    scene.cycles.device = "GPU" if card else "CPU"
    scene.cycles.denoising_use_gpu = card
    scene.render.threads_mode = "FIXED"
    scene.render.threads = parallel.jobs()
    scene.cycles.seed = 0
    scene.cycles.transparent_max_bounces = 256
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.compression = 0
    aspect = resolution[0] / resolution[1]
    cam.data.ortho_scale = height if aspect <= 1 else height * aspect
    az, el = math.radians(azimuth), math.radians(elevation)
    direction = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    target = Vector(_to_blender(np.asarray([center]))[0])
    cam.location = target + direction * 5.0
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    key = cam.rotation_euler.to_matrix() @ Vector((-0.5, 0.6, 1.0)).normalized()
    sun.rotation_euler = key.to_track_quat("Z", "Y").to_euler()
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return scene.render.filepath


def played(path, fps, samples):
    """A GLB as Blender's importer reads it: (vertex counts by mesh, the names of its clips, the places in model space
    of the vertices asked for). `samples`: [(clip, frame, mesh, vertex indices, shape weights or None)].
    Stop at the first missing clip, mesh or vertex."""
    reset_scene()
    scene = bpy.context.scene
    scene.render.fps = fps
    bpy.ops.import_scene.gltf(filepath=str(path))
    armature = next(o for o in scene.objects if o.type == "ARMATURE")
    # The importer also makes empties with the limbs’ names and a mesh for the bones’ display.
    meshes = {o.data.name: o for o in scene.objects if o.type == "MESH" and o.find_armature() == armature}
    counts = {name: len(o.data.vertices) for name, o in meshes.items()}
    for mesh in meshes.values():
        for key in mesh.data.shape_keys.key_blocks if mesh.data.shape_keys else ():
            key.slider_min, key.slider_max = -10, 10
    actions = {a.name: a for a in bpy.data.actions}
    # the importer also puts every clip on an NLA track; mute them so only the chosen action plays
    for track in armature.animation_data.nla_tracks:
        track.mute = True
    places = []
    for clip, frame, name, indices, weights in samples:
        if clip not in actions or name not in meshes or indices.max() >= counts[name]:
            break
        for bone in armature.pose.bones:
            bone.rotation_quaternion, bone.location = (1, 0, 0, 0), (0, 0, 0)
        armature.animation_data.action = actions[clip]
        armature.animation_data.action_slot = actions[clip].slots[0]
        scene.frame_set(frame)
        mesh = meshes[name]
        if weights is not None:
            for key, value in zip(mesh.data.shape_keys.key_blocks[1:], weights, strict=True):
                key.value = value
        evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
        co = np.empty(len(evaluated.data.vertices) * 3, np.float32)
        evaluated.data.vertices.foreach_get("co", co)
        world = np.array(evaluated.matrix_world)
        places.append(_from_blender(co.reshape(-1, 3)[indices] @ world[:3, :3].T + world[:3, 3]))
    return counts, sorted(actions), places
