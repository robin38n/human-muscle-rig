import { existsSync, readFileSync } from "node:fs";
import { basename } from "node:path";
import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";
import { meta } from "../state/harness";
import type { Variant } from "./meta";
import { type ModelLayer, addBeside, loadBeside, loadModel, sampleLayer } from "./model";

// What three.js tells programs apart by, of a mesh the viewer draws: one more of these is one more program.
const kind = ({ geometry, material }: THREE.SkinnedMesh) => {
  const { type, side, transparent, alphaTest, map } = material as THREE.MeshStandardMaterial;
  return {
    ...{ type, side, transparent, cut: alphaTest > 0, map: map?.channel },
    own: (material as THREE.Material).customProgramCacheKey(),
    attributes: ["position", "normal", "tangent", "color"].filter((name) => name in geometry.attributes),
  };
};

describe.skipIf(!meta)("the programs made while the model is on its way", () => {
  afterEach(() => vi.unstubAllGlobals());
  const dist = new URL("../../../unreleased/dist/", import.meta.url);
  const lite = meta?.variants?.lite;
  const models: [file: string | undefined, variant: Variant][] = [
    [meta?.files.glb, "full"],
    [meta?.files.glbMeshopt, "full"],
    [lite?.files.glbMeshopt, "lite"],
  ];

  it.each(models.filter(([file]) => file && existsSync(new URL(file, dist))))(
    "are those that the layers of %s are drawn with at the start",
    async (file, variant) => {
      vi.stubGlobal("self", globalThis);
      vi.stubGlobal("createImageBitmap", async () => ({ width: 1, height: 1, close() {} }));
      const { fetch } = globalThis; // for the palette's picture, which lies in the file
      const read = async (url: string) => new Response(readFileSync(new URL(basename(url), dist)));
      vi.stubGlobal("fetch", (url: string) => (url.startsWith("http") ? read(url) : fetch(url)));
      const palettes = [new THREE.Texture(), new THREE.Texture()] as const;
      const model = await loadModel(`http://rig/${file}`, meta!, ...palettes, variant);
      if (variant === "full" && meta!.face) {
        const face = { file: meta!.face.files.glbMeshopt, layers: meta!.face.layers };
        addBeside(model, meta!, face, await loadBeside("http://rig/", face), ...palettes);
      }
      const drawn = ({ mesh, opaque }: ModelLayer) => new THREE.SkinnedMesh(mesh.geometry, opaque);
      const ahead = kind(sampleLayer(variant === "lite" && lite!.doubleSided));
      for (const layer of Object.values(model.layers)) expect(kind(drawn(layer)), layer.id).toEqual(ahead);
    },
  );
});
