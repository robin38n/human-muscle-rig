// The before-and-after pictures of docs/progress/: the model in the same poses and from the same cameras, a column for
// each state it was in. docs/progress/<topic>.json says what the rows show, the picture is <topic>.jpg beside it.
// Usage: node tools/progress-pictures.mjs <topic> "<state>" [--of <checkout>]
//   <state>  the column to draw, one of the file's `states`
//   --of     the checkout whose built model it shows, else this one: for the state before a change a worktree of the
//            commit before it
// Each run keeps its views in .cache/progress/<topic>/ and lays out the columns that are there.
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { delimiter, dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const of = args.indexOf("--of");
const checkout = of < 0 ? root : resolve(args.splice(of, 2)[1]);
const [topic, state] = args;
if (!topic || !state) {
  console.error('usage: node tools/progress-pictures.mjs <topic> "<state>" [--of <checkout>]');
  process.exit(64);
}

// A row: `label`, over it; `body`, male if left out; what the figure does: `pose`, or `clip` and `time` in seconds, or
// `angles` as in a motion file with the `root`'s place; `layers`, those shown, else what the viewer shows at first;
// `highlight`, structure ids; `shading`, "fine" for the viewer's own shade instead of the baked one; `view`, azimuth and
// elevation in degrees, and `center` and `height` in metres. Any of them may say it for each state by its name:
// { "before": ..., "after": ... }.
const folder = join(root, "docs/progress");
const { states, rows } = JSON.parse(readFileSync(join(folder, `${topic}.json`), "utf8"));
if (!states.includes(state)) throw new Error(`${topic}.json has the states ${states.join(", ")}, not ${state}`);
const bodyOf = (row) => row.body ?? "male";
const inState = (row) => Object.fromEntries(Object.entries(row).map(([key, value]) => [key, value?.[state] ?? value]));

const TILE = 520; // pixels, a view's width and height
const BYTES = 400e3; // the most a picture has
const views = join(root, ".cache/progress", topic);
const viewOf = (column, row) => join(views, `${states.indexOf(column)}-${row}.png`);
mkdirSync(views, { recursive: true });

// the checkout's own moves beside the examples, never a library it links (read when the viewer is built)
process.env.VIEWER_LIBRARY = ["motion", "motion/female"].map((moves) => join(checkout, moves)).join(delimiter);
const { drawn, openViewer } = await import(pathToFileURL(join(checkout, "tools/viewer-session.mjs")).href);

// Shows a row in the viewer; the layers it asks for that this model does not have.
async function show({ pose, clip, time, angles, root, layers, highlight, shading, view, center, height }) {
  const { hmr } = window;
  window.first ??= hmr.state().layers;
  const lacks = (layers ?? []).filter((id) => !(id in window.first));
  if (lacks.length) return lacks;
  if (angles) await hmr.setState({ pose: null, clip: null, angles, ...(root && { rootTranslation: root }) });
  else await hmr.setPose({ pose: pose ?? null, clip: clip ?? null, time: time ?? 0 });
  const shown = Object.entries(window.first).map(([id, on]) => [id, layers ? layers.includes(id) : on]);
  hmr.setLayers(Object.fromEntries(shown));
  await hmr.setState({ highlight: highlight ?? [], scene: { shading: shading ?? "baked" } });
  hmr.setView({ azimuth: view[0], elevation: view[1], center, height });
  hmr.render();
  return [];
}

async function layOut(browser) {
  const columns = states.filter((s) => rows.some((_, i) => existsSync(viewOf(s, i))));
  const image = (s, i) =>
    existsSync(viewOf(s, i))
      ? `<img src="data:image/png;base64,${readFileSync(viewOf(s, i)).toString("base64")}">`
      : "<i>not there yet</i>";
  const page = await browser.newPage();
  await page.setViewportSize({ width: columns.length * (TILE + 12) + 20, height: 400 });
  await page.setContent(`<style>
    main { display: grid; grid-template-columns: repeat(${columns.length}, ${TILE}px); gap: 10px 12px; padding: 16px }
    body { margin: 0; background: #fff; color: #1c2126; font: 17px system-ui, sans-serif }
    h1 { margin: 0; font-size: 22px } p { grid-column: 1 / -1; margin: 6px 0 -4px; color: #4a525c }
    img, i { display: grid; place-items: center; width: ${TILE}px; height: ${TILE}px; color: #8a929b }
  </style><main>${columns.map((s) => `<h1>${s}</h1>`).join("")}${rows
    .map((row, i) => `<p>${row.label}</p>${columns.map((s) => image(s, i)).join("")}`)
    .join("")}</main>`);
  await page.waitForFunction(() => [...document.images].every((img) => img.complete));
  for (let quality = 92; quality > 50; quality -= 3) {
    const jpeg = await page.screenshot({ type: "jpeg", quality, fullPage: true });
    if (jpeg.length > BYTES) continue;
    const file = join(folder, `${topic}.jpg`);
    writeFileSync(file, jpeg);
    return console.log(`${file}: ${columns.join(", ")}; ${Math.round(jpeg.length / 1000)} kB`);
  }
  throw new Error(`${topic}.jpg does not fit ${BYTES / 1000} kB: show fewer rows`);
}

const bodies = [...new Set(rows.map(bodyOf))];
for (const body of bodies) {
  const { page, errors, close } = await openViewer({ viewport: { width: TILE, height: TILE }, body });
  try {
    await page.evaluate(() => window.hmr.setUiVisible(false));
    for (const [i, row] of rows.entries()) {
      if (bodyOf(row) !== body) continue;
      const lacks = await page.evaluate(show, inState(row));
      if (lacks.length) {
        rmSync(viewOf(state, i), { force: true });
        console.log(`${state}: no ${lacks.join(", ")} in this model, "${row.label}" stays empty`);
        continue;
      }
      await drawn(page);
      await page.locator("canvas").screenshot({ path: viewOf(state, i) });
    }
    if (body === bodies.at(-1)) await layOut(page.context().browser());
  } finally {
    await close();
  }
  if (errors.length) throw new Error(errors.join("\n"));
}
