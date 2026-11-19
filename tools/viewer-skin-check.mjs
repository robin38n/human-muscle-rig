// Check that three.js skinning reproduces the reference vertex positions in build/verify/reference.json.
//
//   node tools/viewer-skin-check.mjs                      master GLB, vertices compared by index
//   node tools/viewer-skin-check.mjs --meshopt            compressed GLB: its vertices are reordered and
//                                                         quantised, so each reference point is matched to
//                                                         the nearest skinned vertex instead
//   node tools/viewer-skin-check.mjs --lite [--meshopt]   the lighter model's GLBs, against reference-lite.json
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { openViewer, root } from "./viewer-session.mjs";

const meshopt = process.argv.includes("--meshopt");
const lite = process.argv.includes("--lite");
const meta = JSON.parse(readFileSync(join(root, "dist/human-muscle-rig.json"), "utf8"));
const ref = JSON.parse(readFileSync(join(root, `build/verify/reference${lite ? "-lite" : ""}.json`), "utf8"));
const files = lite ? meta.variants.lite.files : meta.files;
const file = meshopt ? files.glbMeshopt : files.glb;
const { page, errors, close } = await openViewer({ query: lite ? "" : `?glb=${file}` });
if (lite) {
  // The viewer has no switch for the lighter model yet: it gets the file from dist/ and metadata whose only
  // layer is the lighter model's (palette colours do not matter here).
  const layers = meta.variants.lite.layers.map((l) => ({
    ...l,
    defaultColor: meta.layers[0].defaultColor,
    cells: [0, meta.palette.cells - 1],
  }));
  await page.route("**/human-muscle-rig.json", (route) => route.fulfill({ json: { ...meta, layers } }));
  await page.route(`**/${file}`, (route) => route.fulfill({ path: join(root, "dist", file) }));
  await page.goto(`${page.url().split("?")[0]}?glb=${file}`);
  await page.evaluate(() => window.hmr.ready);
}

// Distance from a target to the nearest of `points`, found through a uniform grid instead of a full scan.
function nearestFinder(points, cell = 0.005) {
  const grid = new Map();
  const key = (i, j, k) => `${i},${j},${k}`;
  for (const p of points) {
    const k = key(Math.floor(p[0] / cell), Math.floor(p[1] / cell), Math.floor(p[2] / cell));
    const list = grid.get(k);
    if (list) list.push(p);
    else grid.set(k, [p]);
  }
  return (target) => {
    const [ci, cj, ck] = target.map((v) => Math.floor(v / cell));
    let best = Infinity;
    for (let r = 0; r <= 200; r++) {
      // the shell of cells r away; any point beyond it is at least r cells from the target
      for (let i = -r; i <= r; i++)
        for (let j = -r; j <= r; j++)
          for (let k = -r; k <= r; k++) {
            if (Math.max(Math.abs(i), Math.abs(j), Math.abs(k)) !== r) continue;
            for (const p of grid.get(key(ci + i, cj + j, ck + k)) ?? [])
              best = Math.min(best, Math.hypot(p[0] - target[0], p[1] - target[1], p[2] - target[2]));
          }
      if (best <= r * cell) break;
    }
    return best;
  };
}

const samples = [];
let vertices = 0;
try {
  for (const s of ref.vertexSamples) {
    const got = await page.evaluate(
      ({ clip, time, layer, indices }) => {
        window.hmr.setPose({ clip, time });
        return window.hmr.skinnedPositions(layer, indices);
      },
      { ...s, indices: meshopt ? null : s.indices },
    );
    const deviations = meshopt
      ? s.positions.map(nearestFinder(got))
      : got.map((p, i) => Math.hypot(...p.map((v, k) => v - s.positions[i][k])));
    const dev = Math.max(...deviations);
    vertices += s.positions.length;
    samples.push({ clip: s.clip, time: s.time, layer: s.layer, vertices: s.positions.length, maxDeviation: dev });
    console.log(
      `${s.clip.padEnd(10)} t=${String(s.time).padEnd(4)} ${s.layer.padEnd(11)} max ${(dev * 1000).toFixed(4)} mm`,
    );
  }
} finally {
  await close();
}

const maxDeviation = Math.max(...samples.map((s) => s.maxDeviation));
const ok = maxDeviation <= ref.tolerance && errors.length === 0;
const report = `build/verify/web-skin-check${lite ? "-lite" : ""}${meshopt ? "-meshopt" : ""}.json`;
writeFileSync(
  join(root, report),
  JSON.stringify({ file, maxDeviation, tolerance: ref.tolerance, ok, samples }, null, 2) + "\n",
);
console.log(
  `${file}: max deviation ${(maxDeviation * 1000).toFixed(4)} mm over ${vertices} vertices (tolerance ${ref.tolerance * 1000} mm)`,
);
if (errors.length) console.error(errors.join("\n"));
process.exit(ok ? 0 : 1);
