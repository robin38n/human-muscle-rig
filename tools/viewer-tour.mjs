// Goes through the built viewer as a desktop and as a phone shows it: a muscle picked, a pose shown to its other side and
// back and on the other body and back, every tab opened, the poses and clips shown (all of them once, on the desktop), a
// joint chosen; and on the desktop the rail of tools beside the player on short stages. Any error of the page fails it.
// CI runs it on the viewer with the model of the last release, which move apart between releases, before the two go
// online together (docs/adr/viewer-hosting.md).
// Usage: node tools/viewer-tour.mjs   (VIEWER_BUILT=1: the viewer as it lies in viewer/dist/)
import { drawn, openViewer } from "./viewer-session.mjs";

const SCREENS = [
  { name: "desktop", viewport: { width: 1280, height: 800 }, rows: Infinity },
  { name: "phone", viewport: { width: 390, height: 664 }, touch: true, rows: 1 },
];

// The other side by its switch, on the rail or in a phone's View tab: the hips change places, and back.
async function turnOver(page) {
  const view = page.locator("#tab-view");
  if (await view.isVisible()) await view.click();
  await page.evaluate(() => window.hmr.setPose({ pose: "deep_lunge" }));
  const hips = () =>
    page.evaluate(() => ["thigh_r", "thigh_l"].map((joint) => window.hmr.state().angles[joint]?.flexion ?? 0));
  const [right, left] = await hips();
  for (const [r, l] of [
    [left, right],
    [right, left],
  ]) {
    await page.locator(".rail .other-side > .rail-button, .view-tab .switch").first().click();
    const is = await hips();
    if (Math.abs(is[0] - r) > 0.1 || Math.abs(is[1] - l) > 0.1 || Math.abs(r - l) < 10)
      throw new Error(`the hips are bent ${is}, not ${[r, l]}`);
  }
}

// The other body by its choice, on the rail or in a phone's View tab, which `turnOver` left open, and back: the pose
// stays, and so does the page. Nothing where the one body is built.
async function changeBody(page) {
  const item = page.locator(".rail .sex > .rail-button");
  if (await item.count()) await item.click();
  const choice = page.locator('#sex-menu button, .seg[aria-labelledby="view-sex"] button');
  if (!(await choice.count())) return;
  await page.evaluate(() => {
    window.stays = true;
    return window.hmr.setPose({ pose: "plank" });
  });
  for (const female of [true, false]) {
    await choice.nth(female ? 1 : 0).click();
    await page.waitForFunction((female) => window.hmr.state().model.name.endsWith(".female") === female, female);
    const [pose, stays] = await page.evaluate(() => [window.hmr.state().pose, window.stays]);
    if (pose !== "plank" || !stays) throw new Error(`the other body shows ${pose}${stays ? "" : " on another page"}`);
  }
  if (await item.count()) await item.click();
}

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
  await turnOver(page);
  await changeBody(page);
  let shown = 0;
  for (const tab of await page.locator(".tabs button").all()) {
    await tab.click();
    const folded = page.locator('.shelf-head[aria-expanded="false"]'); // the files of the library
    while (await folded.count()) await folded.first().click();
    for (const row of (await page.locator(".choice").all()).slice(0, rows)) {
      await row.click();
      // resolves once it is shown, a file's clip with all its frames, and fails where it cannot be
      await row.evaluate(({ dataset: { id, kind } }) => window.hmr.setPose({ [kind]: id }));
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
