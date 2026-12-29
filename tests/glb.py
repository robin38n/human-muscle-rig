def primitives(gltf, accessor):
    skins = {node["mesh"]: gltf["skins"][node["skin"]] for node in gltf["nodes"] if "mesh" in node}
    for i, mesh in enumerate(gltf["meshes"]):
        bind = accessor(skins[i]["inverseBindMatrices"])[0].reshape(4, 4)[:3, :3]
        for primitive in mesh["primitives"]:
            part = mesh["name"] if i else primitive["extras"]["layer"]
            yield part, primitive, bind
