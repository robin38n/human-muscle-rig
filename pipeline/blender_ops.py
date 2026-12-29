"""The parts of the pipeline that use Blender: mesh simplification, reference renders and the import of a model."""

import math

import bpy
import numpy as np
from mathutils import Vector

from . import blender, meshops, parallel, trace


def _to_blender(points):
    """Model space (y up, z front) -> Blender (z up, -y front)."""
    p = np.asarray(points, dtype=np.float32)
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], axis=1)


def _from_blender(points):
    p = np.asarray(points, dtype=np.float64)
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1)


def _edges(F):
    """The edges (n, 2) of triangles and the one that begins at each corner, in the order that Blender finds them in on
    8 to 15 cores: left to itself it takes another on fewer or more, and a collapse then leaves other triangles."""
    ends = np.sort(np.stack([np.roll(F, 1, axis=1), F], axis=2).reshape(-1, 2).astype(np.int64), axis=1)
    _, first, which = np.unique(ends[:, 0] << 32 | ends[:, 1], return_index=True, return_inverse=True)
    order = np.lexsort((first, ends[first, 0] % (8 if len(F) >= 1000 else 1)))
    place = np.empty_like(order)
    place[order] = np.arange(len(order))
    return ends[first[order]], np.roll(place[which].reshape(-1, 3), -1, axis=1)


def _new_mesh(name, V, F):
    edges, begins = _edges(F)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", np.ascontiguousarray(V, dtype=np.float32).ravel())
    me.loops.add(len(F) * 3)
    me.loops.foreach_set("vertex_index", np.ascontiguousarray(F, dtype=np.int32).ravel())
    me.edges.add(len(edges))
    me.edges.foreach_set("vertices", edges.astype(np.int32).ravel())
    me.loops.foreach_set("edge_index", begins.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, len(F) * 3, 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(F), 3, dtype=np.int32))
    me.update()
    return me


def _read_mesh(me):
    V = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", V)
    me.calc_loop_triangles()
    F = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", F)
    return V.reshape(-1, 3).astype(np.float64), F.reshape(-1, 3).astype(np.int64)


def collapsed(V, F, ratio, part=None, clean=None):
    """A mesh simplified by quadric edge collapses to a share of its triangles. With `part`, a mask of the vertices,
    only edges within it go, on both sides of the body alike; `clean` goes over the result, a bmesh."""
    import bmesh  # only importable once bpy is loaded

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
    """Quadric edge-collapse simplification to about `target_faces` triangles, without sliver triangles."""
    import bmesh  # only importable once bpy is loaded

    if len(F) <= target_faces:
        return V, F

    def without_slivers(bm):  # they stretch wildly under skinning: near vertices merge, and what collapses goes
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge)
        bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=merge / 4)
        bmesh.ops.triangulate(bm, faces=bm.faces)

    V, F = collapsed(V, F, target_faces / len(F), clean=without_slivers)
    # the cleanup can leave zero-area faces and loose vertices, which would get zero-length normals
    return meshops.compact(V, F[meshops.face_areas(V, F) > 1e-12])


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


@trace.once
def _begin():
    """The scene that all pictures of this process are drawn in, set up with the first: as long as it stays, Cycles
    keeps its session, whose denoiser takes longer to start than a picture to draw. It is in every picture's record."""
    reset_scene()
    render = bpy.context.scene.render
    render.engine = "CYCLES"  # here alone: set again, even to the same, it ends the session
    render.use_persistent_data = True


def _empty_scene():
    """The scene of the picture before without what it showed."""
    _begin()
    scene = bpy.context.scene
    shown = (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras, bpy.data.worlds)
    bpy.data.batch_remove([thing for kind in shown for thing in kind])
    return scene


def _on_card():
    """Has Cycles draw on the graphics card (`blender.card`) and says whether it does."""
    way = blender.card()
    if way is None:
        return False
    cycles = bpy.context.preferences.addons["cycles"].preferences
    cycles.compute_device_type = way
    cycles.get_devices()
    for device in cycles.devices:
        device.use = device.type == way
    return cycles.has_active_device()  # not where the driver is too old for Cycles


def render(layers, path, azimuth, elevation, center, height, resolution, samples=24, background=(0.949, 0.949, 0.957)):
    """Cycles reference render of one orthographic view.

    layers: [{"V", "F", "color": (n, 3) per-vertex sRGB in 0..1, "alpha": float}], model space.
    azimuth 0 looks at the figure's front, 90 at its left side; elevation raises the camera (degrees).
    """
    scene = _empty_scene()
    for i, layer in enumerate(layers):
        if not len(layer["F"]):
            continue
        me = _new_mesh(f"layer{i}", _to_blender(layer["V"]), layer["F"])
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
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
            # a veil: only its surface nearest the camera is drawn, as with the depth pre-pass of the runtimes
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
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    card = _on_card()
    scene.cycles.device = "GPU" if card else "CPU"
    scene.cycles.denoising_use_gpu = card
    scene.render.threads_mode = "FIXED"  # as many threads as worker processes: leave cores for other work
    scene.render.threads = parallel.jobs()
    scene.cycles.seed = 0
    scene.cycles.transparent_max_bounces = 256  # a ray through the veiled figure crosses dozens of surfaces
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.image_settings.file_format = "PNG"
    aspect = resolution[0] / resolution[1]
    cam.data.ortho_scale = height if aspect <= 1 else height * aspect
    az, el = math.radians(azimuth), math.radians(elevation)
    # model direction (sin az cos el, sin el, cos az cos el) in Blender axes (x, -z, y)
    direction = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    target = Vector(_to_blender(np.asarray([center]))[0])
    cam.location = target + direction * 5.0
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    key = cam.rotation_euler.to_matrix() @ Vector((-0.5, 0.6, 1.0)).normalized()  # from the camera's upper left
    sun.rotation_euler = key.to_track_quat("Z", "Y").to_euler()
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return scene.render.filepath


def played(path, fps, samples):
    """A GLB as Blender's importer reads it: (its number of vertices, the names of its clips, the places in model space
    of the vertices asked for). `samples`: [(clip, seconds, indices of vertices)]; the places end at the first of them
    that the importer has no clip or no vertices for."""
    reset_scene()
    scene = bpy.context.scene
    scene.render.fps = fps
    bpy.ops.import_scene.gltf(filepath=str(path))
    armature = next(o for o in scene.objects if o.type == "ARMATURE")
    mesh = next(o for o in scene.objects if o.type == "MESH")
    actions, count = {a.name: a for a in bpy.data.actions}, len(mesh.data.vertices)
    # the importer also puts every clip on an NLA track; mute them so only the chosen action plays
    for track in armature.animation_data.nla_tracks:
        track.mute = True
    places = []
    for clip, seconds, indices in samples:
        if clip not in actions or indices.max() >= count:
            break
        for bone in armature.pose.bones:  # Blender keeps the last pose of bones the next action does not key
            bone.rotation_quaternion, bone.location = (1, 0, 0, 0), (0, 0, 0)
        armature.animation_data.action = actions[clip]
        armature.animation_data.action_slot = actions[clip].slots[0]
        scene.frame_set(int(round(seconds * fps)))
        evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
        co = np.empty(len(evaluated.data.vertices) * 3, np.float32)
        evaluated.data.vertices.foreach_get("co", co)
        world = np.array(evaluated.matrix_world)
        places.append(_from_blender(co.reshape(-1, 3)[indices] @ world[:3, :3].T + world[:3, 3]))
    return count, sorted(actions), places
