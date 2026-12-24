// Check that three.js skinning reproduces the reference vertex positions in build/verify/reference.json.
//
//   node tools/viewer-skin-check.mjs                      master GLB, vertices compared by index
//   node tools/viewer-skin-check.mjs --meshopt            compressed GLB: its vertices are reordered and
//                                                         quantised, so each reference point is matched to
//                                                         the nearest skinned vertex instead, and the rigid shift
//                                                         of the figure, one for all layers of a frame, is judged
//                                                         apart from the deviation left (tools/skin-deviation.mjs)
//   node tools/viewer-skin-check.mjs --lite [--meshopt]   the lighter model's GLBs, against reference-lite.json
//   node tools/viewer-skin-check.mjs --cover --meshopt    skin and fat on the full model, with their morphs, against
//                                                         reference-cover.json; the file the viewer loads. The same
//                                                         for the face (--face) and the complete model (--complete)
//
// The viewer's own engine loads, poses and skins the file (viewer/src/engine/model.ts), here in Node: three.js works out
// where a vertex goes in JavaScript, so that no browser and no build of the viewer take part.
import { readFileSync, writeFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { join } from "node:path";
import { build, dist, name, root } from "./body.mjs";
import { measureFrame, passes, SHIFT_LIMIT } from "./skin-deviation.mjs";

// what three.js's loader asks a browser for: itself, how far it is, and the palette's picture, which no vertex reads
globalThis.self ??= globalThis;
globalThis.ProgressEvent ??= Event;
globalThis.createImageBitmap ??= async () => ({ width: 1, height: 1, close() {} });
// the viewer's sources name each other without the ending, as its bundler reads them
registerHooks({ resolve: (name, from, next) => next(/^\.\/\w+$/.test(name) ? `${name}.ts` : name, from) });
const { addBeside, loadBeside, loadModel, setPose, skinnedPositions } = await import("../viewer/src/engine/model.ts");

const meshopt = process.argv.includes("--meshopt");
const lite = process.argv.includes("--lite");
const beside = ["face", "cover", "complete"].find((of) => process.argv.includes(`--${of}`));
const of = lite ? "-lite" : beside ? `-${beside}` : "";
const meta = JSON.parse(readFileSync(join(root, dist, `${name}.json`), "utf8"));
const ref = JSON.parse(readFileSync(join(root, build, `verify/reference${of}.json`), "utf8"));
const files = lite ? meta.variants.lite.files : meta.files;
const errors = [];
console.error = (...said) => errors.push(said.join(" ")); // three.js reports there what it could not load
const urlOf = (file) => URL.createObjectURL(new Blob([readFileSync(join(root, dist, file))]));
const own = meshopt ? files.glbMeshopt : files.glb;
const model = await loadModel(urlOf(own), meta, null, null, lite ? "lite" : "full");
const file = beside ? meta[beside].files[meshopt ? "glbMeshopt" : "glb"] : own;
if (beside) {
  // the complete model's parts have the names of the layers, and stand in for the figure's own here
  const layers = meta[beside].layers.map((layer, index) => (typeof layer === "string" ? { id: layer, index } : layer));
  const files = [{ file: urlOf(file), layers, morphs: beside === "face" ? [] : meta.cover.morphs }];
  addBeside(model, files, await loadBeside("", files), null, null);
}

// the layers of a frame are measured together: the figure has one shift, and a layer off the others is deformation
const samples = [];
let vertices = 0;
const mm = (v) => (v * 1000).toFixed(4);
for (const layers of Map.groupBy(ref.vertexSamples, (s) => `${s.clip} ${s.time}`).values()) {
  setPose(model, layers[0].clip, layers[0].time);
  const skinned = layers.map((s) => ({
    reference: s.positions,
    got: skinnedPositions(model, s.layer, meshopt ? null : s.indices),
  }));
  measureFrame(skinned, meshopt).forEach((m, i) => {
    const s = layers[i];
    vertices += s.positions.length;
    samples.push({
      clip: s.clip,
      time: s.time,
      layer: s.layer,
      vertices: s.positions.length,
      maxDeviation: m.max,
      shift: m.shift,
      left: m.left,
    });
    console.log(
      `${s.clip.padEnd(10)} t=${String(s.time).padEnd(4)} ${s.layer.padEnd(11)} max ${mm(m.max)} mm${meshopt ? `, shift ${mm(m.shift)} mm, left ${mm(m.left)} mm` : ""}`,
    );
  });
}

const worst = (key) => Math.max(...samples.map((s) => s[key]));
const [maxDeviation, shift, left] = ["maxDeviation", "shift", "left"].map(worst);
const ok = passes({ max: maxDeviation, shift, left }, ref.tolerance, meshopt) && errors.length === 0;
// a compressed file keeps the root's translation to 12 bits, which a root far from the origin outgrows
const note =
  meshopt && shift > SHIFT_LIMIT
    ? `rigid shift ${mm(shift)} mm exceeds ${SHIFT_LIMIT * 1000} mm: a root further than 2 m from the origin exceeds what 12 bits hold; \`--level medium\` of glTF-Transform's meshopt (pipeline/build.py) stores the animation exactly`
    : undefined;
const report = `${build}/verify/web-skin-check${of}${meshopt ? "-meshopt" : ""}.json`;
const result = { file, maxDeviation, tolerance: ref.tolerance, ok, samples };
if (meshopt) Object.assign(result, { shift, shiftLimit: SHIFT_LIMIT, left, note });
writeFileSync(join(root, report), JSON.stringify(result, null, 2) + "\n");
console.log(
  `${file}: max deviation ${mm(maxDeviation)} mm over ${vertices} vertices (tolerance ${ref.tolerance * 1000} mm)` +
    (meshopt
      ? `; shift ${mm(shift)} mm (limit ${SHIFT_LIMIT * 1000} mm), left ${mm(left)} mm (limit ${ref.tolerance * 1000} mm)`
      : ""),
);
if (note) console.warn(note);
if (errors.length) console.warn(errors.join("\n"));
process.exit(ok ? 0 : 1);
