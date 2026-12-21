// Goes through the built viewer as a desktop and as a phone shows it: a muscle picked, every tab opened, the poses and
// clips shown (all of them once, on the desktop), a joint chosen. Any error of the page fails it. CI runs it on the viewer
// with the model of the last release, which move apart between releases, before the two go online together
// (docs/adr/viewer-hosting.md).
// Usage: node tools/viewer-tour.mjs   (VIEWER_BUILT=1: the viewer as it lies in viewer/dist/)
import { openViewer } from "./viewer-session.mjs";

const SCREENS = [
  { name: "desktop", viewport: { width: 1280, height: 800 }, rows: Infinity },
  { name: "phone", viewport: { width: 390, height: 664 }, touch: true, rows: 1 },
];

async function tour(page, rows) {
  const stage = await page.locator("#view").boundingBox();
  await page.mouse.click(stage.x + stage.width / 2 + 8, stage.y + stage.height * 0.36); // beside the navel
  if (!(await page.evaluate(() => window.hmr.state().highlight.length))) throw new Error("a click picked no muscle");
  let shown = 0;
  for (const tab of await page.locator(".tabs button").all()) {
    await tab.click();
    for (const row of (await page.locator(".choice").all()).slice(0, rows)) {
      await row.click();
      shown++;
    }
  }
  if (!shown) throw new Error("no pose or clip is listed");
  await page.locator("#tab-joints").click();
  await page.locator(".legend .side").first().click();
  await page.locator(".inspector .range").first().waitFor();
  return shown;
}

for (const { name, rows, ...screen } of SCREENS) {
  const { page, errors, close } = await openViewer(screen);
  try {
    const shown = await tour(page, rows);
    if (errors.length) throw new Error(errors.join("\n"));
    console.log(`${name}: every tab, ${shown} poses and clips, no error`);
  } finally {
    await close();
  }
}
