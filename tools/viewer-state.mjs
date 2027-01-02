import { mkdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { BODIES, filesOf } from "./body.mjs";
import { drawn, openViewer, root } from "./viewer-session.mjs";

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    out: { type: "string", default: join(root, "build/renders/state.png") },
    ui: { type: "boolean", default: false },
    tab: { type: "string" },
  },
});
const [file] = positionals;
if (!file) {
  console.error("usage: node tools/viewer-state.mjs state.json [--out file.png] [--ui [--tab poses]]");
  process.exit(64);
}
const state = JSON.parse(readFileSync(file, "utf8"));
const out = resolve(values.out);
const { ui, tab } = values;
const [width, height] = state.viewport ?? [1100, 900];
const body = BODIES.find((id) => filesOf(id).name === state.model?.name) ?? BODIES[0];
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
    await page.setViewportSize({ width: width + 800, height });
    const panel = await page.evaluate(() => document.querySelector("#panel").offsetWidth);
    await page.setViewportSize({ width: width + panel, height });
  }
  await page.evaluate(
    async ({ state, ui }) => {
      window.hmr.setUiVisible(ui);
      await window.hmr.setState(state);
      window.hmr.render();
    },
    { state, ui },
  );
  if (ui && tab) await page.locator(`#tab-${tab}`).click();
  else if (ui && state.making) await page.locator("#tab-moves").click();
  else if (ui && state.reach?.length && !state.otherSide) {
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
