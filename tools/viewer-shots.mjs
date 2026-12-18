// Render every shot of build/verify/shots.json with the web viewer: those of the full model, then the lighter
// model's (`lite` in the file), which the viewer shows with its switch.
// Usage: node tools/viewer-shots.mjs [--out build/renders/web]
import { mkdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { build } from "./body.mjs";
import { openViewer, root } from "./viewer-session.mjs";

const outArg = process.argv.indexOf("--out");
const outDir = resolve(root, outArg > 0 ? process.argv[outArg + 1] : `${build}/renders/web`);
const fixture = JSON.parse(readFileSync(join(root, build, "verify/shots.json"), "utf8"));
const [width, height] = fixture.size;
const groups = [
  ["full", fixture.shots],
  ["lite", fixture.lite ?? []],
];

mkdirSync(outDir, { recursive: true });
const { page, errors, close } = await openViewer({ viewport: { width, height } });

try {
  await page.evaluate(() => window.hmr.setUiVisible(false));
  for (const [variant, shots] of groups) {
    for (const shot of shots) {
      await page.evaluate(
        async ({ shot, variant, opacity }) => {
          const { hmr } = window;
          hmr.setVariant(variant);
          hmr.setMode(shot.mode, opacity);
          hmr.setHighlight(shot.highlightCells);
          hmr.setRoles(shot.roles ?? {}); // structure ids with their intensity, by role
          await hmr.setPose({ clip: shot.clip, time: shot.time, pose: shot.pose });
          hmr.setView({ ...shot.view, center: shot.frame.center, height: shot.frame.height });
          hmr.render();
        },
        { shot, variant, opacity: fixture.xrayOpacity },
      );
      const file = join(outDir, `${shot.name}.png`);
      await page.locator("canvas").screenshot({ path: file });
      console.log(`${shot.name.padEnd(18)} ${variant.padEnd(4)} ${shot.mode.padEnd(8)} -> ${file}`);
    }
  }
} finally {
  await close();
}

if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
console.log(`${groups.reduce((n, [, shots]) => n + shots.length, 0)} shots rendered`);
