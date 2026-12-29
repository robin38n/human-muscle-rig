// Screenshots of the interface in its main states, to review a change to it by eye.
// Usage: node tools/viewer-ui-shots.mjs [--phone] [--out build/renders/ui] [--size 1440x900,900x700,640x800]
//          [--lang en,de] [--theme light,dark]    (--phone: a phone's layout, --size 390x664,844x340,320x454)
import { mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { drawn, knobAt, openBrowser, picture, root } from "./viewer-session.mjs";

const arg = (name, fallback) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : fallback;
};
const phone = process.argv.includes("--phone");
const outDir = resolve(root, arg("out", "build/renders/ui"));
const sizes = arg("size", phone ? "390x664,844x340,320x454" : "1440x900,900x700,640x800").split(",");
const langs = arg("lang", "en").split(",");
const themes = arg("theme", "light,dark").split(",");
const PAGES = 3; // at once, each some 500 MB

// An item of the rail over the figure by its kind (mode, models, layers, scene, other-side, use, stretch, deep, centre), or of
// the view's buttons at its right (previous, reset, frame, zoom-in, zoom-out, view-menu, full-screen).
const rail = (page, kind) => page.locator(`:is(.rail, .view-tools) .${kind} > .rail-button`);

// The pointer parked in the stage's corner, where it touches no row, button or handle: it would leave a hover or a label
// beside the rail.
const away = (page) => page.mouse.move(0, 0);

// The scenes that show the pointer at work: the name of what it rests on, the menu of it, a knob of the axes and a
// handle's tag where they are pointed at, and a handle held by the drag.
const POINTER = new Set(["name", "menu", "axes", "joints-selected", "joints-drag", "compare-joints-drag"]);

// Click an item of the rail, then move the pointer away.
async function press(page, kind) {
  await rail(page, kind).click();
  await away(page);
}

// A choice of a flyout of the rail (the view mode: 0 solid, 1 X-ray, 2 isolate; the model: 0 full, 1 lite, 2 compare),
// the flyout closed again by its button.
async function choose(page, kind, i) {
  await rail(page, kind).click();
  await page.locator(`.rail .${kind} .popover > .seg button`).nth(i).click();
  await press(page, kind);
}
const model = (page, i) => choose(page, "models", i);

// An option of a line of the scene flyout: of the floor (line 0: none, shadow, grid) or the background (1: plain, studio).
const sceneOption = (page, line, i) => page.locator(".rail .scene .setting").nth(line).locator("button").nth(i);

// A place on the stage, as shares of its width and height.
async function onStage(page, x, y) {
  const box = await page.locator("#view").boundingBox();
  return [box.x + box.width * x, box.y + box.height * y];
}

// A pose of the Stills tab or a move of the Clips tab by its name, in either language (a library may come first).
const pose = (page, name) => page.locator(".choice").filter({ hasText: name });

// The clip shown, stopped at one moment, the same in every run.
const still = (page) => page.evaluate(() => window.hmr.setPose({ clip: "jumping_jack", time: 0.5 }));

// Each scene continues from the one before it.
const SCENES = [
  ["anatomy", async () => {}],
  [
    "anatomy-highlight",
    async (page) => {
      await page.locator(".group-head .row-main").nth(1).click(); // a whole group
      await page.locator(".group-head .twirl").nth(2).click();
      await page.locator(".members .side").first().click(); // one side of one muscle
    },
  ],
  [
    "name", // of what the pointer rests on, once the figure has been still for a moment
    async (page) => {
      await page.mouse.move(...(await onStage(page, 0.5, 0.4)));
      await page.locator(".named").waitFor();
    },
  ],
  ["menu", async (page) => page.mouse.click(...(await onStage(page, 0.5, 0.4)), { button: "right" })],
  ["hidden", async (page) => page.locator('.stage-menu [role="menuitem"]').nth(2).click()], // what lies under it
  [
    "view-menu",
    async (page) => {
      await page.locator(".tray .link").last().click(); // all shown again
      await rail(page, "view-menu").click();
    },
  ],
  [
    "axes", // one knob pressed, the view straight along it, and another pointed at
    async (page) => {
      await rail(page, "view-menu").click();
      if (!(await page.locator(".view-axes").isVisible())) return; // a low stage has none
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
      await page.locator(".rail .mode .popover > .seg button").nth(1).click(); // its options in the flyout
      await away(page);
    },
  ],
  [
    "xray-layers",
    async (page) => {
      await rail(page, "layers").click();
      await page.locator(".popover .check").nth(2).uncheck(); // tendons and fasciae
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
      await page.locator(".legend li").nth(6).locator(".side").first().click(); // right wrist
      await page.locator(".overlay .handle").nth(1).hover(); // the tag of another handle
    },
  ],
  [
    "joints-drag",
    async (page) => {
      const box = await page.locator(".overlay .handle").nth(5).boundingBox(); // right elbow
      const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
      await page.mouse.move(x, y);
      await page.mouse.down();
      await page.mouse.move(x - 40, y - 60, { steps: 8 });
      return () => page.mouse.up(); // held while the picture is taken
    },
  ],
  [
    "in-use",
    async (page) => {
      await page.locator("#tab-poses").click();
      await pose(page, /Deep lunge|Tiefer Ausfallschritt/).click();
      await press(page, "use"); // the muscles the pose uses, and the legend
      await press(page, "reset");
    },
  ],
  ["in-use-stretched", async (page) => press(page, "stretch")], // both, and both ramps
  ["in-use-deep", async (page) => page.locator(".stage-foot .legend .link").click()], // what covers deep muscles is glass
  [
    "other-side", // the same without the glass, right and left changed over
    async (page) => {
      await press(page, "deep");
      await press(page, "other-side");
    },
  ],
  [
    "in-use-given", // as the file gives it, which has nothing for this pose and says so; the stretch stays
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
      await page.locator(".transport .play").click(); // the one picture that differs from run to run: it plays
    },
  ],
  [
    "debug",
    async (page) => {
      await still(page); // so the marked point stays on its muscle
      await page.locator("#tab-debug").click();
      await page.locator(".debug .switch").check(); // marking, not the Stretched switch
      const box = await page.locator("#view").boundingBox();
      await page.mouse.click(box.x + box.width / 2, box.y + box.height * 0.45);
    },
  ],
  [
    "scene-plain", // the shadow alone on a plain background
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
    "scene-centre", // the centre of mass marked, with its plumb line, by its switch of the rail
    async (page) => {
      await page.keyboard.press("Escape");
      await rail(page, "centre").click();
      await away(page);
    },
  ],
  [
    "theme-menu",
    async (page) => {
      await rail(page, "centre").click(); // not marked in the shots that follow
      await page.locator(".menu.theme > button").click();
    },
  ],
  [
    "lite",
    async (page) => {
      await page.keyboard.press("Escape");
      await page.locator("#tab-anatomy").click();
      await model(page, 1); // the lighter model: solid only, no layers
    },
  ],
  ["lite-search", async (page) => page.locator(".search input").fill("iliac")], // a deep muscle that shows through a patch
  [
    "compare",
    async (page) => {
      await page.locator(".search input").fill("");
      await model(page, 2); // both, side by side, in one pose and one view
      await press(page, "reset");
      await page.locator(".group-head .row-main").nth(1).click(); // a whole group, lit in both
    },
  ],
  ["compare-joints", async (page) => page.locator("#tab-joints").click()], // handles on both
  [
    "compare-joints-drag",
    async (page) => {
      const handles = page.locator(".overlay .handle");
      const each = (await handles.count()) / 2;
      const box = await handles.nth(each + 5).boundingBox(); // right elbow, in the right half
      const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
      await page.mouse.move(x, y);
      await page.mouse.down();
      await page.mouse.move(x - 30, y - 50, { steps: 8 });
      return () => page.mouse.up(); // held while the picture is taken: the left figure follows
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
      await pose(page, /Deep lunge|Tiefer Ausfallschritt/).click(); // a pose that stretches muscles
      await press(page, "stretch"); // blue in both
      await press(page, "reset");
    },
  ],
  [
    "compare-in-use",
    async (page) => {
      await pose(page, /Deep lunge|Tiefer Ausfallschritt/).click();
      await press(page, "use"); // the same colours in both halves
    },
  ],
  [
    "compare-grid",
    async (page) => {
      await rail(page, "scene").click();
      await sceneOption(page, 0, 2).click(); // the grid and the studio, once for each half
      await away(page);
    },
  ],
  // Wide poses in one model, then Compare: the view goes back, so that both figures stay whole.
  ...[
    ["compare-wide-t-pose", /^\s*(T-pose|T-Pose)\s*$/],
    ["compare-wide-side-split", /^\s*(Side split|Seitspagat)\s*$/],
    ["compare-wide-equipment", /Chin-up, hanging|Untergriff, hängend/], // the bar is kept in view too
  ].map(([name, label]) => [
    name,
    async (page) => {
      // the scene's flyout, once: a second Escape would take the highlight away
      if (await page.locator(".popover").count()) await page.keyboard.press("Escape");
      await model(page, 0);
      await page.locator("#tab-poses").click();
      await pose(page, label).click();
      await press(page, "reset");
      await model(page, 2); // no reset after it
    },
  ]),
  [
    "compare-close-up", // zoomed to the feet in one model: Compare keeps the detail at the same scale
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
  // The rail folded into its button, then full screen (the browser's, or the window filled), where it starts folded.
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
      await page.locator(".rail .fold").click(); // unfolded again in the window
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
      // left after the picture, so that the next window size can be set
      return async () => {
        await rail(page, "full-screen").click();
        await page.waitForFunction(() => !document.fullscreenElement);
      };
    },
  ],
];

// A phone's (ADR 49): its tabs open and fold their sheet, its View tab has the switches of the rail (0
// the other side, 1 in use, 2 stretched, 3 the centre of mass).
const tab = (page, id) => page.locator(`#tab-${id}`).tap();
const toggle = (page, i) => page.locator(".view-tab .switch").nth(i).tap();
const PHONE = [
  ["start", async () => {}],
  [
    "tapped", // a muscle, named at the foot
    async (page) => {
      const box = await page.locator("#view").boundingBox();
      await page.touchscreen.tap(box.x + box.width / 2 + 8, box.y + box.height * 0.36);
    },
  ],
  [
    "held", // a finger that rests on it: what can be done with it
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
    "anatomy-search", // the sheet over the whole screen
    async (page) => {
      await page.locator(".search input").tap();
      await page.locator(".search input").fill("bi");
    },
  ],
  ["anatomy-found", async (page) => page.locator(".structure .row-main").first().tap()], // makes room for the figure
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
  // forced: on a narrow screen other handles lie over it, and a finger takes the nearest (ui/Overlay.svelte)
  ["joint", async (page) => page.locator(".overlay .handle").nth(5).tap({ force: true })], // its sliders, not the list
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

// Each run is a first visit in its window size, language and theme.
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
    // else the viewer takes a coarser one somewhere on the way, as no graphics card draws here
    await window.hmr.setState({ scene: { ...window.hmr.state().scene, shading: "fine" } });
  });
  await page.mouse.move(0, 0); // off the panel, where it would leave a hover
  for (const [i, [name, act]] of (phone ? PHONE : SCENES).entries()) {
    const after = await act(page);
    if (!POINTER.has(name)) await away(page); // the interface at rest: no row or button drawn pointed at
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
