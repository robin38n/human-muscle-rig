"""The figure's parts as a reader takes them from the plain GLB."""


def primitives(gltf, accessor):
    """Part id, primitive and its bind for row vectors. At rest the joint cancels the inverse bind's translation."""
    skins = {node["mesh"]: gltf["skins"][node["skin"]] for node in gltf["nodes"] if "mesh" in node}
    for i, mesh in enumerate(gltf["meshes"]):
        bind = accessor(skins[i]["inverseBindMatrices"])[0].reshape(4, 4)[:3, :3]
        for primitive in mesh["primitives"]:
            part = mesh["name"] if i else primitive["extras"]["layer"]
            yield part, primitive, bind
