// Goes through the built viewer as a desktop and as a phone shows it: a muscle picked, every tab opened, the poses and
// clips shown (all of them once, on the desktop), a joint chosen; and on the desktop the rail of tools beside the player
// on short stages. Any error of the page fails it. CI runs it on the viewer with the model of the last release, which move
// apart between releases, before the two go online together (docs/adr/viewer-hosting.md).
// Usage: node tools/viewer-tour.mjs   (VIEWER_BUILT=1: the viewer as it lies in viewer/dist/)
import { drawn, openViewer } from "./viewer-session.mjs";

const SCREENS = [
  { name: "desktop", viewport: { width: 1280, height: 800 }, rows: Infinity },
  { name: "phone", viewport: { width: 390, height: 664 }, touch: true, rows: 1 },
];

// The rail stands clear of the player and in the stage, whatever its height.
async function railFits(page) {
  await page.locator("#tab-moves").click();
  await page.evaluate(() => window.hmr.setPose({ clip: "squat" }));
  for (const [width, height] of [
    [640, 400],
    [640, 680],
    [900, 353],
    [900, 557],
    [1280, 800],
  ]) {
    await page.setViewportSize({ width, height });
    await drawn(page);
    const [stage, rail, player] = await page.evaluate(() =>
      [".stage", ".rail", ".transport"].map((s) => document.querySelector(s).getBoundingClientRect().toJSON()),
    );
    if (rail.bottom > stage.bottom || (rail.bottom > player.top && rail.right > player.left))
      throw new Error(`the rail does not fit a stage of ${stage.width} by ${stage.height}`);
  }
}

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
    if (!screen.touch) await railFits(page);
    if (errors.length) throw new Error(errors.join("\n"));
    console.log(`${name}: every tab, ${shown} poses and clips, no error`);
  } finally {
    await close();
  }
}
