import { mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { drawn, knobAt, openBrowser, picture, root } from "./viewer-session.mjs";

const { values } = parseArgs({
  options: {
    phone: { type: "boolean", default: false },
    out: { type: "string", default: "build/renders/ui" },
    size: { type: "string" },
    lang: { type: "string", default: "en" },
    theme: { type: "string", default: "light,dark" },
  },
});
const { phone } = values;
const outDir = resolve(root, values.out);
const sizes = (values.size ?? (phone ? "390x664,844x340,320x454" : "1440x900,900x700,640x800")).split(",");
const langs = values.lang.split(",");
const themes = values.theme.split(",");
const PAGES = 3;

const rail = (page, kind) => page.locator(`:is(.rail, .view-tools) .${kind} > .rail-button`);

const away = (page) => page.mouse.move(0, 0);

const POINTER = new Set(["name", "menu", "axes", "joints-selected", "joints-drag", "compare-joints-drag"]);

async function press(page, kind) {
  await rail(page, kind).click();
  await away(page);
}

async function choose(page, kind, i) {
  await rail(page, kind).click();
  await page.locator(`.rail .${kind} .popover > .seg button`).nth(i).click();
  await press(page, kind);
}
const model = (page, i) => choose(page, "models", i);

const sceneOption = (page, line, i) => page.locator(".rail .scene .setting").nth(line).locator("button").nth(i);

async function onStage(page, x, y) {
  const box = await page.locator("#view").boundingBox();
  return [box.x + box.width * x, box.y + box.height * y];
}

const pose = (page, name) => page.locator(".choice").filter({ hasText: name });

const still = (page) => page.evaluate(() => window.hmr.setPose({ clip: "jumping_jack", time: 0.5 }));

const SCENES = [
  ["anatomy", async () => {}],
  [
    "anatomy-highlight",
    async (page) => {
      await page.locator(".group-head .row-main").nth(1).click();
      await page.locator(".group-head .twirl").nth(2).click();
      await page.locator(".members .side").first().click();
    },
  ],
  [
    "name",
    async (page) => {
      await page.mouse.move(...(await onStage(page, 0.5, 0.4)));
      await page.locator(".named").waitFor();
    },
  ],
  ["menu", async (page) => page.mouse.click(...(await onStage(page, 0.5, 0.4)), { button: "right" })],
  ["hidden", async (page) => page.locator('.stage-menu [role="menuitem"]').nth(2).click()],
  [
    "view-menu",
    async (page) => {
      await page.locator(".tray .link").last().click();
      await rail(page, "view-menu").click();
    },
  ],
  [
    "axes",
    async (page) => {
      await rail(page, "view-menu").click();
      if (!(await page.locator(".view-axes").isVisible())) return;
      await page.mouse.click(...(await knobAt(page, "left")));
      await drawn(page);
      await page.mouse.move(...(await knobAt(page, "back")));
    },
  ],
  [
    "anatomy-search",
    async (page) => {
      await press(page, "reset");
      await page.locator(".search input").fill("bi");
    },
  ],
  [
    "xray",
    async (page) => {
      await page.locator(".search input").fill("");
      await rail(page, "mode").click();
      await page.locator(".rail .mode .popover > .seg button").nth(1).click();
      await away(page);
    },
  ],
  [
    "xray-layers",
    async (page) => {
      await rail(page, "layers").click();
      await page.locator(".popover .check").nth(2).uncheck();
      await away(page);
    },
  ],
  [
    "isolate",
    async (page) => {
      await page.locator(".popover .check").nth(2).check();
      await press(page, "layers");
      await choose(page, "mode", 2);
    },
  ],
  ["isolate-empty", async (page) => page.locator(".tray .link").last().click()],
  [
    "poses",
    async (page) => {
      await choose(page, "mode", 0);
      await page.locator(".group-head .row-main").nth(22).click();
      await page.locator("#tab-poses").click();
      await pose(page, /Deep lunge|Tiefer Ausfallschritt/).click();
      await press(page, "reset");
    },
  ],
  ["joints", async (page) => page.locator("#tab-joints").click()],
  [
    "joints-selected",
    async (page) => {
      await page.locator(".legend li").nth(6).locator(".side").first().click();
      await page.locator(".overlay .handle").nth(1).hover();
    },
  ],
  [
    "joints-drag",
    async (page) => {
      const box = await page.locator(".overlay .handle").nth(5).boundingBox();
      const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
      await page.mouse.move(x, y);
      await page.mouse.down();
      await page.mouse.move(x - 40, y - 60, { steps: 8 });
      return () => page.mouse.up();
    },
  ],
  [
    "in-use",
    async (page) => {
      await page.locator("#tab-poses").click();
      await pose(page, /Deep lunge|Tiefer Ausfallschritt/).click();
      await press(page, "use");
      await press(page, "reset");
    },
  ],
  ["in-use-stretched", async (page) => press(page, "stretch")],
  ["in-use-deep", async (page) => press(page, "deep")],
  [
    "other-side",
    async (page) => {
      await press(page, "deep");
      await press(page, "other-side");
    },
  ],
  [
    "in-use-given",
    async (page) => {
      await press(page, "other-side");
      await pose(page, /^\s*(Front split|Spagat)\s*$/).click();
      await page.locator("#tab-debug").click();
      await page.getByRole("button", { name: /^(Show the file's|Die der Datei zeigen)$/ }).click();
    },
  ],
  [
    "moves",
    async (page) => {
      await page.getByRole("button", { name: /^(Work it out|Berechnen)$/ }).click();
      await press(page, "use");
      await press(page, "stretch");
      await page.locator("#tab-moves").click();
      await pose(page, /^\s*(Jumping jack|Hampelmann)/).click();
      await still(page);
      await press(page, "reset");
      await page.locator(".transport .play").click();
    },
  ],
  [
    "debug",
    async (page) => {
      await still(page);
      await page.locator("#tab-debug").click();
      await page.locator(".debug .switch").check();
      const box = await page.locator("#view").boundingBox();
      await page.mouse.click(box.x + box.width / 2, box.y + box.height * 0.45);
    },
  ],
  [
    "scene-plain",
    async (page) => {
      await rail(page, "scene").click();
      await sceneOption(page, 0, 1).click();
      await sceneOption(page, 1, 0).click();
      await away(page);
    },
  ],
  [
    "scene-no-floor",
    async (page) => {
      await sceneOption(page, 0, 0).click();
      await sceneOption(page, 1, 1).click();
      await away(page);
    },
  ],
  [
    "scene-centre",
    async (page) => {
      await page.keyboard.press("Escape");
      await rail(page, "centre").click();
      await away(page);
    },
  ],
  [
    "theme-menu",
    async (page) => {
      await rail(page, "centre").click();
      await page.locator(".menu.theme > button").click();
    },
  ],
  [
    "lite",
    async (page) => {
      await page.keyboard.press("Escape");
      await page.locator("#tab-anatomy").click();
      await model(page, 1);
    },
  ],
  ["lite-search", async (page) => page.locator(".search input").fill("iliac")],
  [
    "compare",
    async (page) => {
      await page.locator(".search input").fill("");
      await model(page, 2);
      await press(page, "reset");
      await page.locator(".group-head .row-main").nth(1).click();
    },
  ],
  ["compare-joints", async (page) => page.locator("#tab-joints").click()],
  [
    "compare-joints-drag",
    async (page) => {
      const handles = page.locator(".overlay .handle");
      const each = (await handles.count()) / 2;
      const box = await handles.nth(each + 5).boundingBox();
      const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
      await page.mouse.move(x, y);
      await page.mouse.down();
      await page.mouse.move(x - 30, y - 50, { steps: 8 });
      return () => page.mouse.up();
    },
  ],
  [
    "compare-moves",
    async (page) => {
      await page.locator("#tab-moves").click();
      await pose(page, /^\s*(Jumping jack|Hampelmann)/).click();
      await still(page);
      await press(page, "reset");
    },
  ],
  [
    "compare-stretched",
    async (page) => {
      await page.locator("#tab-poses").click();
      await pose(page, /Deep lunge|Tiefer Ausfallschritt/).click();
      await press(page, "stretch");
      await press(page, "reset");
    },
  ],
  [
    "compare-in-use",
    async (page) => {
      await pose(page, /Deep lunge|Tiefer Ausfallschritt/).click();
      await press(page, "use");
    },
  ],
  [
    "compare-grid",
    async (page) => {
      await rail(page, "scene").click();
      await sceneOption(page, 0, 2).click();
      await away(page);
    },
  ],
  ...[
    ["compare-wide-t-pose", /^\s*(T-pose|T-Pose)\s*$/],
    ["compare-wide-side-split", /^\s*(Side split|Seitspagat)\s*$/],
    ["compare-wide-equipment", /Chin-up, hanging|Untergriff, hängend/],
  ].map(([name, label]) => [
    name,
    async (page) => {
      if (await page.locator(".popover").count()) await page.keyboard.press("Escape");
      await model(page, 0);
      await page.locator("#tab-poses").click();
      await pose(page, label).click();
      await press(page, "reset");
      await model(page, 2);
    },
  ]),
  [
    "compare-close-up",
    async (page) => {
      await model(page, 0);
      await pose(page, /^\s*(Standing|Stand)\s*$/).click();
      await press(page, "reset");
      await page.evaluate(() =>
        window.hmr.setState({
          camera: { type: "perspective", position: [0.5, 0.35, 1.6], target: [0, 0.12, 0], fov: 35 },
        }),
      );
      await model(page, 2);
    },
  ],
  [
    "rail-folded",
    async (page) => {
      await model(page, 0);
      await press(page, "reset");
      await page.locator(".rail .fold").click();
      await away(page);
    },
  ],
  [
    "full-screen",
    async (page) => {
      await page.locator(".rail .fold").click();
      await rail(page, "full-screen").click();
      await page.waitForFunction(() => document.fullscreenElement || !document.fullscreenEnabled);
      await away(page);
    },
  ],
  [
    "full-screen-rail",
    async (page) => {
      await page.locator(".rail .fold").click();
      await rail(page, "view-menu").click();
      await away(page);
      return async () => {
        await rail(page, "full-screen").click();
        await page.waitForFunction(() => !document.fullscreenElement);
      };
    },
  ],
];

const tab = (page, id) => page.locator(`#tab-${id}`).tap();
const toggle = (page, i) => page.locator(".view-tab .switch").nth(i).tap();
const PHONE = [
  ["start", async () => {}],
  [
    "tapped",
    async (page) => {
      const box = await page.locator("#view").boundingBox();
      await page.touchscreen.tap(box.x + box.width / 2 + 8, box.y + box.height * 0.36);
    },
  ],
  [
    "held",
    async (page) => {
      const [x, y] = await onStage(page, 0.52, 0.36);
      const touch = await page.context().newCDPSession(page);
      await touch.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x, y }] });
      await page.locator(".stage-menu").waitFor();
      await touch.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
    },
  ],
  [
    "anatomy",
    async (page) => {
      await page.keyboard.press("Escape");
      await tab(page, "anatomy");
    },
  ],
  [
    "anatomy-search",
    async (page) => {
      await page.locator(".search input").tap();
      await page.locator(".search input").fill("bi");
    },
  ],
  ["anatomy-found", async (page) => page.locator(".structure .row-main").first().tap()],
  [
    "stills",
    async (page) => {
      await tab(page, "poses");
      await pose(page, /^\s*(Planche)\s*$/).tap();
    },
  ],
  [
    "clips",
    async (page) => {
      await tab(page, "moves");
      await pose(page, /^\s*(Jumping jack|Hampelmann)/).tap();
      await still(page);
    },
  ],
  ["clips-folded", async (page) => page.locator(".grabber").tap()],
  ["joints", async (page) => tab(page, "joints")],
  ["joint", async (page) => page.locator(".overlay .handle").nth(5).tap({ force: true })],
  ["view", async (page) => tab(page, "view")],
  ["view-xray", async (page) => page.locator(".view-tab .mode .seg button").nth(1).tap()],
  [
    "in-use-stretched",
    async (page) => {
      await page.locator(".view-tab .mode .seg button").first().tap();
      for (const i of [1, 2]) await toggle(page, i);
      await tab(page, "poses");
      await pose(page, /Deep lunge|Tiefer Ausfallschritt/).tap();
    },
  ],
  [
    "in-use-deep",
    async (page) => {
      await tab(page, "view");
      await toggle(page, 3);
    },
  ],
  [
    "other-side",
    async (page) => {
      await toggle(page, 3);
      await toggle(page, 0);
    },
  ],
  [
    "about",
    async (page) => {
      await page.locator(".grabber").tap();
      await page.locator(".about-model").tap();
    },
  ],
];

async function shoot(page, size, lang, theme) {
  const [width, height] = size.split("x").map(Number);
  await page.setViewportSize({ width, height });
  await page.evaluate(
    ([lang, theme]) => {
      localStorage.clear();
      localStorage.setItem("hmr.lang", lang);
      localStorage.setItem("hmr.theme", theme);
    },
    [lang, theme],
  );
  await page.reload();
  await page.evaluate(async () => {
    await window.hmr.ready;
    await window.hmr.setState({ scene: { ...window.hmr.state().scene, shading: "fine" } });
  });
  await page.mouse.move(0, 0);
  for (const [i, [name, act]] of (phone ? PHONE : SCENES).entries()) {
    const after = await act(page);
    if (!POINTER.has(name)) await away(page);
    await drawn(page);
    const file = join(outDir, `${size}-${lang}-${theme}-${String(i + 1).padStart(2, "0")}-${name}.png`);
    writeFileSync(file, await picture(page));
    if (typeof after === "function") await after();
    console.log(file);
  }
}

mkdirSync(outDir, { recursive: true });
const runs = sizes.flatMap((size) => langs.flatMap((lang) => themes.map((theme) => [size, lang, theme])));
const { newPage, errors, close } = await openBrowser({ touch: phone });
try {
  const pages = Array.from({ length: Math.min(PAGES, runs.length) }, async () => {
    const page = await newPage();
    while (runs.length) await shoot(page, ...runs.shift());
  });
  await Promise.all(pages);
} finally {
  await close();
}
if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
