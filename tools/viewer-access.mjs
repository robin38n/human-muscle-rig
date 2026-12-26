// Runs axe-core on the viewer, in each theme and language: every tab, the Scene flyout of the rail with the centre of
// mass marked by its switch, the View menu, the menu of a structure and Anatomy with that hidden, the Clips tab with a
// clip being made whose chosen key lets go (and its refusal showing), and the Joints tab with a joint selected and every
// slider moved (the reset button of a slider is disabled until it is moved, and axe leaves a disabled control out).
// axe-core is no dependency of the repo and none is kept in it: AXE_CORE names the axe.min.js of a copy.
// Usage: AXE_CORE=/path/to/axe.min.js node tools/viewer-access.mjs [--lang en,de] [--theme light,dark]
// Exits 1 and lists the violations, or says none were found.
import { readFileSync } from "node:fs";
import { PUBLIC_MOVES } from "./body.mjs";
import { drawn, openViewer } from "./viewer-session.mjs";

process.env.VIEWER_LIBRARY ??= PUBLIC_MOVES;

const arg = (name, fallback) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : fallback;
};
if (!process.env.AXE_CORE) {
  console.error("AXE_CORE names the axe.min.js of an axe-core copy: the repo does not carry one");
  process.exit(64);
}
const AXE = readFileSync(process.env.AXE_CORE, "utf8");
const TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa", "best-practice"];
const langs = arg("lang", "en,de").split(",");
const themes = arg("theme", "light,dark").split(",");

// Three keys of the pike held on palms and balls, the middle one letting go of its right ball.
const hold = { flat_palm: { prop: "floor" }, ball: { prop: "floor" } };
const making = {
  name: "check",
  key: 1,
  poses: {},
  clip: {
    keys: [
      { time: 0, pose: "pike", hold },
      { time: 1, pose: "pike", hold, letGo: ["ball_r"] },
      { time: 2, pose: "pike", hold },
    ],
  },
};

const found = [];
const { page, errors, close } = await openViewer({ viewport: { width: 1440, height: 900 } });
const check = async (scene) => {
  await page.mouse.move(0, 0);
  await drawn(page);
  const violations = await page.evaluate(async (tags) => {
    const result = await window.axe.run(document, { runOnly: { type: "tag", values: tags } });
    return result.violations.flatMap((v) =>
      v.nodes.map(
        (n) => `${v.id}: ${n.target.join(" ")}: ${(n.failureSummary ?? "").replace(/\s+/g, " ").slice(0, 200)}`,
      ),
    );
  }, TAGS);
  for (const violation of violations) found.push(`${scene}: ${violation}`);
};

try {
  for (const lang of langs) {
    for (const theme of themes) {
      const where = `${lang} ${theme}`;
      await page.evaluate(() => localStorage.clear());
      await page.reload();
      await page.evaluate(() => window.hmr.ready);
      await page.locator(`.panel-head button[lang="${lang}"]`).click();
      await page.locator(".menu.theme > button").click();
      await page.locator(`.menu.theme button[value="${theme}"]`).click();
      await page.keyboard.press("Escape");
      await page.evaluate(AXE);
      for (const tab of ["anatomy", "poses", "moves", "joints", "debug"]) {
        await page.locator(`#tab-${tab}`).click();
        await check(`${where}, ${tab}`);
      }
      // the centre of mass switched on by its item of the rail, then the scene's flyout
      await page.locator(".rail-item.centre .rail-button").click();
      await page.locator(".rail-item.scene .rail-button").click();
      await check(`${where}, the scene's flyout`);
      await page.keyboard.press("Escape");
      await page.locator(".view-menu .rail-button").click();
      await check(`${where}, the View menu`);
      await page.keyboard.press("Escape");
      await page.locator("#tab-anatomy").click();
      const stage = await page.locator("#view").boundingBox();
      await page.mouse.click(stage.x + stage.width / 2, stage.y + stage.height * 0.4, { button: "right" });
      await check(`${where}, the menu of a structure`);
      await page.locator('.stage-menu [role="menuitem"]').nth(2).click();
      await check(`${where}, a structure hidden`);
      // a clip being made: the key that lets go, then the last key, which cannot
      await page.evaluate((making) => window.hmr.setState({ making }), making);
      await page.locator("#tab-moves").click();
      await check(`${where}, moves, a key that lets go`);
      await page.locator(".keys .choice").last().click();
      await page.locator(".key-letgo .side").first().click();
      await check(`${where}, moves, a refusal`);
      // joints: elbow, knee and wrist selected in turn, every slider moved so that its reset button is enabled
      await page.locator("#tab-joints").click();
      for (const row of [5, 9, 6]) {
        await page.locator(".legend li").nth(row).locator(".side").first().click();
        for (const head of await page.locator(".inspector .section-head").all()) {
          if ((await head.getAttribute("aria-expanded")) === "false") await head.click();
        }
        const sliders = page.locator(".inspector .slider .range");
        for (let i = 0; i < (await sliders.count()); i++) {
          await sliders.nth(i).evaluate((el) => {
            const [min, max, step] = [Number(el.min), Number(el.max), Number(el.step) || 1];
            el.value = String(Math.round((min + (max - min) * 0.35) / step) * step);
            el.dispatchEvent(new Event("input", { bubbles: true }));
            el.dispatchEvent(new Event("change", { bubbles: true }));
          });
        }
        await check(`${where}, joints ${row}, sliders moved`);
      }
    }
  }
} finally {
  await close();
}
if (errors.length) console.error(errors.join("\n"));
console.log(found.length ? found.join("\n") : "no violations");
process.exit(found.length || errors.length ? 1 : 0);
