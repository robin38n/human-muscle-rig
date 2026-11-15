// Render every shot of build/verify/shots.json with the web viewer.
// Usage: node tools/viewer-shots.mjs [--out build/renders/web]
import { mkdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { openViewer, root } from "./viewer-session.mjs";

const outArg = process.argv.indexOf("--out");
const outDir = resolve(root, outArg > 0 ? process.argv[outArg + 1] : "build/renders/web");
const fixture = JSON.parse(readFileSync(join(root, "build/verify/shots.json"), "utf8"));
const [width, height] = fixture.size;

mkdirSync(outDir, { recursive: true });
const { page, errors, close } = await openViewer({ viewport: { width, height } });

try {
  await page.evaluate(() => window.hmr.setUiVisible(false));
  for (const shot of fixture.shots) {
    await page.evaluate(
      ({ shot, opacity }) => {
        const { hmr } = window;
        hmr.setMode(shot.mode, opacity);
        hmr.setHighlight(shot.highlightCells);
        hmr.setPose({ clip: shot.clip, time: shot.time, pose: shot.pose });
        hmr.setView({ ...shot.view, center: shot.frame.center, height: shot.frame.height });
        hmr.render();
      },
      { shot, opacity: fixture.xrayOpacity },
    );
    const file = join(outDir, `${shot.name}.png`);
    await page.locator("canvas").screenshot({ path: file });
    console.log(`${shot.name.padEnd(18)} ${shot.mode.padEnd(8)} -> ${file}`);
  }
} finally {
  await close();
}

if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
console.log(`${fixture.shots.length} shots rendered`);
