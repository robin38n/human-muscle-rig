import * as THREE from "three";
import { fetchFile } from "../ahead";
import type { Body } from "../bodies";
import type { Meta, MotionFile, Variant } from "../engine/meta";
import { loadBeside, loadModel } from "../engine/model";
import { Outline } from "../engine/outline";
import { createPaletteTexture } from "../engine/palette";
import { type Picker, createPicker } from "../engine/pick";
import { Materials, loadSetups } from "../engine/props";
import type { FigureParts } from "./figure.svelte";
import { readLibrary } from "./files";

export async function loadFigure(
  base: string,
  shelf: string,
  body: Body,
  glb: string | null = null,
  progress?: (share: number) => void,
): Promise<Omit<FigureParts, "pickers">> {
  const res = await fetchFile(base + body.metadata);
  if (!res.ok) throw new Error(`metadata not found (${res.status})`);
  const meta: Meta = await res.json();
  const palette = createPaletteTexture(meta.palette);
  const veilPalette = createPaletteTexture(meta.palette);
  const lite = meta.variants?.lite;
  const files: Partial<Record<Variant, string>> = { full: meta.files.glbMeshopt, lite: lite?.files.glbMeshopt };
  let start: Variant = "full";
  if (glb && /^[\w.-]+\.glb$/.test(glb)) {
    start = lite && Object.values(lite.files).includes(glb) ? "lite" : "full";
    files[start] = glb;
  }
  const examples = async (): Promise<MotionFile> => {
    if (!meta.files.motion) return {};
    const found = await fetch(base + meta.files.motion);
    if (!found.ok) throw new Error(`motion file not found (${found.status})`);
    return found.json();
  };
  const materials = new Materials(meta.finishes);
  const load = (v: Variant, hears?: (share: number) => void) =>
    loadModel(base + files[v], meta, palette, veilPalette, v, hears, fetchFile(base + files[v]));
  const [full, lighter, setups, motion] = await Promise.all([
    load("full", progress),
    start === "lite" ? load("lite") : undefined,
    loadSetups(base, meta, materials),
    examples(),
  ]);

  const own = body.id === "male" ? shelf : `${shelf}${body.id}/`;
  const later: FigureParts["later"] = {
    async library(figure, hears) {
      const pause = () => new Promise((done) => setTimeout(done));
      for (const file of await readLibrary(own, hears)) {
        const read = figure.motion.read(file);
        await pause();
        figure.motion.shelve(read);
        await pause();
      }
    },
  };
  if (files.lite && !lighter) later.lite = async (figure, hears) => figure.addLite(await load("lite", hears));
  if (meta.face) {
    const face = { file: meta.face.files.glbMeshopt, layers: meta.face.layers };
    later.face = async (figure, hears) =>
      figure.addBeside(face, await loadBeside(base, face, hears, fetchFile(base + face.file)));
  }
  const figures = { full, ...(lighter && { lite: lighter }) };
  const drawn = { figures, setups, materials, palette, veilPalette, outline: Outline.of(full, meta) };
  return { meta, body, files, start, motion, later, ...drawn };
}

export function pickersOf(
  renderer: THREE.WebGLRenderer,
  stage: THREE.Scene,
  { meta, figures }: Pick<FigureParts, "meta" | "figures">,
): Partial<Record<Variant, Picker>> {
  return Object.fromEntries(Object.entries(figures).map(([v, m]) => [v, createPicker(renderer, stage, m!, meta)]));
}
