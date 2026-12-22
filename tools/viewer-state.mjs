// Rebuild a view copied from the viewer's Debug tab and save it as an image.
// Usage: node tools/viewer-state.mjs state.json [--out build/renders/state.png] [--ui [--tab poses]]
//   --ui   keep the interface (panel, marked points, handles; the Clips tab for a clip being made, the Holds of the
//          Joints tab for limbs that reach); the canvas keeps the copied size
//   --tab  with --ui, the tab of the panel shown instead: anatomy, poses, moves, joints or debug
import { mkdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { BODIES, filesOf } from "./body.mjs";
import { drawn, openViewer, root } from "./viewer-session.mjs";

const file = process.argv[2];
if (!file || file.startsWith("--")) {
  console.error("usage: node tools/viewer-state.mjs state.json [--out file.png] [--ui [--tab poses]]");
  process.exit(64);
}
const state = JSON.parse(readFileSync(file, "utf8"));
const outArg = process.argv.indexOf("--out");
const out = resolve(outArg > 0 ? process.argv[outArg + 1] : join(root, "build/renders/state.png"));
const ui = process.argv.includes("--ui");
const tabArg = process.argv.indexOf("--tab");
const tab = tabArg > 0 ? process.argv[tabArg + 1] : null;
const [width, height] = state.viewport ?? [1100, 900];
const body = BODIES.find((id) => filesOf(id).name === state.model?.name) ?? BODIES[0]; // the one it was copied from
const { name, dist } = filesOf(body);
const meta = JSON.parse(readFileSync(join(root, dist, `${name}.json`), "utf8"));
if (state.model?.version && state.model.version !== meta.version) {
  console.warn(`the state was copied from model ${state.model.version}; ${dist}/ holds ${meta.version}`);
}

if ((state.variant === "lite" || state.compare) && !meta.variants?.lite) {
  console.warn(`the state shows the lighter model; ${dist}/ has none, so the full model is rendered`);
}

mkdirSync(dirname(out), { recursive: true });
const query = state.model?.file ? `?glb=${state.model.file}` : "";
const { page, errors, close } = await openViewer({ viewport: { width, height }, query, body });
try {
  if (ui) {
    // widen the window by the panel, so the canvas keeps the copied size
    await page.setViewportSize({ width: width + 800, height });
    const panel = await page.evaluate(() => document.querySelector("#panel").offsetWidth);
    await page.setViewportSize({ width: width + panel, height });
  }
  await page.evaluate(
    async ({ state, ui }) => {
      window.hmr.setUiVisible(ui);
      await window.hmr.setState(state); // a clip of the library or a file is placed first
      window.hmr.render();
    },
    { state, ui },
  );
  if (ui && tab) await page.locator(`#tab-${tab}`).click();
  else if (ui && state.making)
    await page.locator("#tab-moves").click(); // the clip being made is edited there
  else if (ui && state.reach?.length && !state.otherSide) {
    // limbs that reach are switched in the Holds of the Joints tab, which shows the side written
    await page.locator("#tab-joints").click();
    const holds = page.locator(".holds-head");
    if ((await holds.getAttribute("aria-expanded")) === "false") await holds.click();
    await page.locator(".anchors .side").last().scrollIntoViewIfNeeded();
  }
  await drawn(page);
  await (ui ? page : page.locator("canvas")).screenshot({ path: out });
} finally {
  await close();
}
for (const [i, m] of (state.marks ?? []).entries()) {
  console.log(`mark ${i + 1}: ${m.structure} (${m.layer}) vertex ${m.vertex}, rest [${m.rest.join(", ")}]`);
}
if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
console.log(`-> ${out}`);
