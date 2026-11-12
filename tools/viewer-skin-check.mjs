// Check that three.js skinning reproduces the reference vertex positions in build/verify/reference.json.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { openViewer, root } from "./viewer-session.mjs";

const ref = JSON.parse(readFileSync(join(root, "build/verify/reference.json"), "utf8"));
const { page, errors, close } = await openViewer();

const samples = [];
let vertices = 0;
try {
  for (const s of ref.vertexSamples) {
    const got = await page.evaluate(({ clip, time, layer, indices }) => {
      window.hmr.setPose({ clip, time });
      return window.hmr.skinnedPositions(layer, indices);
    }, s);
    const dev = Math.max(...got.map((p, i) => Math.hypot(...p.map((v, k) => v - s.positions[i][k]))));
    vertices += got.length;
    samples.push({ clip: s.clip, time: s.time, layer: s.layer, vertices: got.length, maxDeviation: dev });
    console.log(`${s.clip.padEnd(10)} t=${String(s.time).padEnd(4)} ${s.layer.padEnd(11)} max ${(dev * 1000).toFixed(4)} mm`);
  }
} finally {
  await close();
}

const maxDeviation = Math.max(...samples.map((s) => s.maxDeviation));
const ok = maxDeviation <= ref.tolerance && errors.length === 0;
writeFileSync(
  join(root, "build/verify/web-skin-check.json"),
  JSON.stringify({ maxDeviation, tolerance: ref.tolerance, ok, samples }, null, 2) + "\n",
);
console.log(`max deviation ${(maxDeviation * 1000).toFixed(4)} mm over ${vertices} vertices (tolerance ${ref.tolerance * 1000} mm)`);
if (errors.length) console.error(errors.join("\n"));
process.exit(ok ? 0 : 1);
