// How long the viewer takes for a frame of a clip on the page of a phone: median, 95th percentile and frames a second, of
// each clip. A frame counts from the pose asked for until the graphics chip has drawn it (a pixel is read back), so the
// screen's own rate does not hide what is left. The slower of two graphics chips is taken where there are two, and the
// processor is slowed.
// Usage: node tools/viewer-speed.mjs [--clips squat,chin_up] [--frames 120] [--slower 4] [--desktop] [--body female]
// Written to build/speed.json. Nothing else should run on the machine meanwhile.
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { chromium } from "playwright";
import { startServer } from "./serve.mjs";
import { ensureBuilt, root } from "./viewer-session.mjs";

const { values } = parseArgs({
  options: {
    clips: { type: "string", default: "squat,chin_up,push_up,jumping_jack" },
    frames: { type: "string", default: "120" },
    slower: { type: "string", default: "4" },
    desktop: { type: "boolean", default: false },
    body: { type: "string", default: "male" },
  },
});
const GOAL = 33.3; // milliseconds, 30 frames a second

if (!process.env.VIEWER_BUILT) ensureBuilt();
const { server, port } = await startServer(0, join(root, "viewer", "dist"));
const browser = await chromium.launch({
  channel: "chromium",
  args: ["--enable-gpu", "--ignore-gpu-blocklist", "--force_low_power_gpu"].concat(
    process.platform === "win32" ? ["--use-angle=d3d11"] : [],
  ),
});
const page = await browser.newPage(
  values.desktop
    ? { viewport: { width: 1280, height: 800 } }
    : { viewport: { width: 390, height: 664 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true },
);
await page.goto(`http://localhost:${port}/?body=${values.body}`);
await page.evaluate(() => window.hmr.ready);
const devtools = await page.context().newCDPSession(page);
await devtools.send("Emulation.setCPUThrottlingRate", { rate: Number(values.slower) });

const measured = await page.evaluate(
  async ([clips, frames]) => {
    const canvas = document.querySelector("canvas");
    const gl = canvas.getContext("webgl2");
    const chip = gl.getExtension("WEBGL_debug_renderer_info");
    const meta = await fetch(
      [...performance.getEntriesByType("resource")].find((r) => /human-muscle-rig(\.\w+)?\.json/.test(r.name)).name,
    );
    const lengths = Object.fromEntries((await meta.json()).clips.map((c) => [c.name, c.duration]));
    const pixel = new Uint8Array(4);
    const out = {};
    for (const clip of clips) {
      if (!lengths[clip]) throw new Error(`no clip ${clip}`);
      const took = [];
      for (let k = -10; k < frames; k++) {
        await new Promise(requestAnimationFrame);
        const begin = performance.now();
        await window.hmr.setPose({ clip, time: (Math.max(k, 0) / frames) * lengths[clip] });
        window.hmr.render();
        gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
        if (k >= 0) took.push(performance.now() - begin); // the first ones make shaders and buffers
      }
      out[clip] = took;
    }
    return {
      chip: gl.getParameter(chip ? chip.UNMASKED_RENDERER_WEBGL : gl.RENDERER),
      size: [canvas.width, canvas.height],
      out,
    };
  },
  [values.clips.split(","), Number(values.frames)],
);
await browser.close();
server.close();

const at = (sorted, share) => sorted[Math.min(sorted.length - 1, Math.ceil(share * sorted.length) - 1)];
const rows = Object.entries(measured.out).map(([clip, took]) => {
  const sorted = took.toSorted((a, b) => a - b);
  return { clip, median: at(sorted, 0.5), p95: at(sorted, 0.95), most: sorted.at(-1) };
});
console.log(
  `${measured.chip}, ${measured.size.join(" x ")} pixels, processor ${values.slower} times slower, ${values.body}`,
);
for (const { clip, median, p95, most } of rows) {
  const fast = `${(1000 / median).toFixed(0)} frames a second`;
  console.log(
    `  ${clip.padEnd(20)} median ${median.toFixed(1)} ms (${fast}), 95 % ${p95.toFixed(1)}, most ${most.toFixed(1)}`,
  );
}
mkdirSync(join(root, "build"), { recursive: true });
const said = {
  chip: measured.chip,
  size: measured.size,
  slower: Number(values.slower),
  body: values.body,
  goal: GOAL,
  rows,
};
writeFileSync(join(root, "build", "speed.json"), JSON.stringify(said, null, 1));
if (rows.some((row) => row.p95 > GOAL)) {
  console.error(`more than ${GOAL} ms for one frame in twenty`);
  process.exitCode = 1;
}
