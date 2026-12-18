// Check that three.js skinning reproduces the reference vertex positions in build/verify/reference.json.
//
//   node tools/viewer-skin-check.mjs                      master GLB, vertices compared by index
//   node tools/viewer-skin-check.mjs --meshopt            compressed GLB: its vertices are reordered and
//                                                         quantised, so each reference point is matched to
//                                                         the nearest skinned vertex instead, and the rigid shift
//                                                         of the figure, one for all layers of a frame, is judged
//                                                         apart from the deviation left (tools/skin-deviation.mjs)
//   node tools/viewer-skin-check.mjs --lite [--meshopt]   the lighter model's GLBs, against reference-lite.json,
//                                                         shown by the viewer's own switch
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { build, dist, name } from "./body.mjs";
import { measureFrame, passes, SHIFT_LIMIT } from "./skin-deviation.mjs";
import { openViewer, root } from "./viewer-session.mjs";

const meshopt = process.argv.includes("--meshopt");
const lite = process.argv.includes("--lite");
const meta = JSON.parse(readFileSync(join(root, dist, `${name}.json`), "utf8"));
const ref = JSON.parse(readFileSync(join(root, build, `verify/reference${lite ? "-lite" : ""}.json`), "utf8"));
const files = lite ? meta.variants.lite.files : meta.files;
const file = meshopt ? files.glbMeshopt : files.glb;
// ?glb= starts the viewer on the model the file belongs to, the lighter one for its files
const { page, errors, close } = await openViewer({ query: `?glb=${file}` });

// the layers of a frame are measured together: the figure has one shift, and a layer off the others is deformation
const samples = [];
let vertices = 0;
const mm = (v) => (v * 1000).toFixed(4);
try {
  for (const layers of Map.groupBy(ref.vertexSamples, (s) => `${s.clip} ${s.time}`).values()) {
    const skinned = [];
    for (const s of layers) {
      // one Float64Array, exact and far quicker for Playwright to pass than an array per vertex
      const flat = await page.evaluate(
        async ({ clip, time, layer, indices }) => {
          await window.hmr.setPose({ clip, time });
          return new Float64Array(window.hmr.skinnedPositions(layer, indices).flat());
        },
        { ...s, indices: meshopt ? null : s.indices },
      );
      const got = Array.from({ length: flat.length / 3 }, (_, i) => [flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]]);
      skinned.push({ reference: s.positions, got });
    }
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
} finally {
  await close();
}

const worst = (key) => Math.max(...samples.map((s) => s[key]));
const [maxDeviation, shift, left] = ["maxDeviation", "shift", "left"].map(worst);
const ok = passes({ max: maxDeviation, shift, left }, ref.tolerance, meshopt) && errors.length === 0;
// a compressed file keeps the root's translation to 12 bits, which a root far from the origin outgrows
const note =
  meshopt && shift > SHIFT_LIMIT
    ? `rigid shift ${mm(shift)} mm exceeds ${SHIFT_LIMIT * 1000} mm: a root further than 2 m from the origin exceeds what 12 bits hold; \`--level medium\` of glTF-Transform's meshopt (pipeline/build.py) stores the animation exactly`
    : undefined;
const report = `${build}/verify/web-skin-check${lite ? "-lite" : ""}${meshopt ? "-meshopt" : ""}.json`;
const result = { file, maxDeviation, tolerance: ref.tolerance, ok, samples };
if (meshopt) Object.assign(result, { shift, shiftLimit: SHIFT_LIMIT, left, note });
writeFileSync(join(root, report), JSON.stringify(result, null, 2) + "\n");
console.log(
  `${file}: max deviation ${mm(maxDeviation)} mm over ${vertices} vertices (tolerance ${ref.tolerance * 1000} mm)` +
    (meshopt
      ? `; shift ${mm(shift)} mm (limit ${SHIFT_LIMIT * 1000} mm), left ${mm(left)} mm (limit ${ref.tolerance * 1000} mm)`
      : ""),
);
if (note) console.error(note);
if (errors.length) console.error(errors.join("\n"));
process.exit(ok ? 0 : 1);
