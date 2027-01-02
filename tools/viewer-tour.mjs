import { PUBLIC_MOVES } from "./body.mjs";
import { drawn, knobAt, openViewer } from "./viewer-session.mjs";

process.env.VIEWER_LIBRARY ??= PUBLIC_MOVES;

const SCREENS = [
  { name: "desktop", viewport: { width: 1280, height: 800 }, rows: Infinity },
  { name: "phone", viewport: { width: 390, height: 664 }, touch: true, motion: true, rows: 1 },
];

async function turnByFinger(page) {
  const azimuth = () => page.evaluate(() => window.hmr.state().view.azimuth);
  const before = await azimuth();
  const touch = await page.context().newCDPSession(page);
  const at = (type, x) =>
    touch.send("Input.dispatchTouchEvent", { type, touchPoints: x === undefined ? [] : [{ x, y: 300 }] });
  const framesKeepUp = () => drawn(page);
  await framesKeepUp();
  await at("touchStart", 100);
  for (let x = 120; x <= 280; x += 20) {
    await at("touchMove", x);
    await framesKeepUp();
  }
  await at("touchEnd");
  await page.waitForFunction((from) => Math.abs(window.hmr.state().view.azimuth - from) > 40, before, {
    timeout: 5000,
  });
}

async function wayBack(page, move, share) {
  const button = page.locator(".view-tools > .previous > .rail-button, .stage > .previous");
  const azimuth = () => page.evaluate(() => window.hmr.state().view.azimuth);
  if (await button.count()) throw new Error("there is a way back before the view was moved");
  const reset = () =>
    page.locator(":is(.view-tools, .stage) > .reset").evaluate((node) => {
      const { x, y } = node.getBoundingClientRect();
      return `${x}, ${y}, ${node.querySelector(".rail-button")?.tabIndex}`;
    });
  const [before, stands] = [await azimuth(), await reset()];
  await move(page);
  const turned = await azimuth();
  await button.waitFor();
  if ((await reset()) !== stands) throw new Error(`Reset view goes from ${stands} to ${await reset()} as it comes`);
  await button.click();
  const back = await azimuth();
  if (Math.abs(back - before) > Math.max(0.1, share * Math.abs(turned - before)))
    throw new Error(`the way back from ${turned} leads to ${back}, not to ${before}`);
}
const turnByKey = (page) => page.locator("#view").press("2");

async function belly(page) {
  const { x, y, width, height } = await page.locator("#view").boundingBox();
  return [x + width / 2 + 8, y + height * 0.36];
}

async function stepsBack(page) {
  const flyout = () => page.locator(".rail .mode > .rail-button").click();
  const press = async () => page.mouse.click(...(await belly(page)));
  for (const [step, does, shows] of [
    ["a click", press, "closed normal picked"],
    ["I", () => page.keyboard.press("i"), "closed isolate picked"],
    ["a search", () => page.locator(".search input").first().fill("a"), "closed isolate picked searched"],
    ["its Escape", () => page.keyboard.press("Escape"), "closed isolate picked"],
    ["a flyout", flyout, "open isolate picked"],
    ["the first Escape", () => page.keyboard.press("Escape"), "closed isolate picked"],
    ["the second", () => page.keyboard.press("Escape"), "closed normal picked"],
    ["the third", () => page.keyboard.press("Escape"), "closed normal none"],
    ["a flyout again", flyout, "open normal none"],
    ["a press beside it", press, "closed normal none"],
  ]) {
    await does();
    await drawn(page);
    const is = await page.evaluate(() => {
      const { mode, highlight } = window.hmr.state();
      const searched = document.querySelector(".search input").value ? ["searched"] : [];
      const flyout = document.querySelector(".rail .popover") ? "open" : "closed";
      return [flyout, mode, highlight.length ? "picked" : "none", ...searched];
    });
    if (is.join(" ") !== shows) throw new Error(`after ${step}: ${is.join(" ")}, not ${shows}`);
  }
}

async function startsAsLeft(page) {
  const heads = await page.evaluate(() => {
    const several = "head" in window.hmr.state();
    if (several) localStorage.setItem("hmr.head", "plain");
    localStorage.setItem("hmr.tab", "moves");
    return several;
  });
  await page.addInitScript(() => {
    window.rows = () => [...document.querySelectorAll('[role="tree"] .choice')].map((row) => row.dataset.id).join();
    new MutationObserver(() => {
      if (document.querySelector("#boot") || !window.hmr?.state) return;
      window.first ??= { head: window.hmr.state().head };
      window.first.rows ||= window.rows();
    }).observe(document, { childList: true, subtree: true });
  });
  await page.reload();
  await page.evaluate(() => window.hmr.ready);
  await drawn(page);
  const [{ head, rows }, all] = await page.evaluate(() => [window.first, window.rows()]);
  if (heads && head !== "plain") throw new Error("the first picture lacks the head chosen last time");
  if (!all || rows !== all) throw new Error(`the list shows ${rows} at first, then ${all}`);

  let arrive;
  const held = new Promise((done) => (arrive = done));
  await page.route("**/library/**", async (route) => (await held, route.continue()));
  await page.reload();
  await page.locator(".loadbar .icon-btn").click();
  await page.locator(".choice").first().waitFor();
  arrive();
  await page.evaluate(() => window.hmr.ready);
  await drawn(page);
  const joined = await page.evaluate(() => window.rows());
  if (joined !== all) throw new Error(`the list shows ${joined} once the library joined, not ${all}`);
}

async function keysAtOnce(page) {
  const shows = async (key, side) => {
    await page.keyboard.press(key);
    const azimuth = await page.evaluate(() => window.hmr.state().view.azimuth);
    if (Math.abs(Math.abs(azimuth) - side) > 0.1) throw new Error(`key ${key} shows ${azimuth}, not ${side}`);
  };
  await shows("3", 90);
  await shows("ArrowRight", 105);
  for (const tool of ["reset", "frame", "zoom-in", "use", "use"]) {
    await page.locator(`:is(.view-tools, .rail) .${tool} > .rail-button`).click();
    await shows("2", 180);
  }
  await page.evaluate(() => window.hmr.setPose({ clip: "squat" }));
  await page.locator(".transport .range").click();
  await shows("3", 90);
  const time = () => page.evaluate(() => window.hmr.state().clip.time);
  const before = await time();
  await page.keyboard.press(",");
  const back = await time();
  await page.keyboard.press("ArrowRight");
  if (!(back < before && back < (await time()))) throw new Error("the track's keys do not step or move it");
  await page.locator(".view-tools .reset > .rail-button").click();
}

async function knobsLead(page) {
  const view = () =>
    page.evaluate(() => {
      const { azimuth, elevation } = window.hmr.state().view;
      return `${Math.round(azimuth)}, ${Math.round(elevation)}`;
    });
  for (const [i, side] of ["front", "back", "left", "right", "top", "bottom"].entries()) {
    await drawn(page);
    await page.mouse.click(...(await knobAt(page, side)));
    const shown = await view();
    await page.keyboard.press(String(i + 1));
    if (shown !== (await view())) throw new Error(`the ${side} knob shows ${shown}, its key ${await view()}`);
    await page.locator(".view-tools .reset > .rail-button").click();
  }
}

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

async function listFollows(page) {
  await page.evaluate(() => window.hmr.setPose({ clip: "squat" }));
  await page.locator("#tab-poses").click();
  await page.locator("#view").press("PageUp");
  await page.waitForFunction(() => {
    const row = [...document.querySelectorAll(".choice")].at(-1);
    const [{ top, bottom }, list] = [row, row.closest(".scroll")].map((node) => node.getBoundingClientRect());
    return row.ariaSelected === "true" && top >= list.top && bottom <= list.bottom;
  });
}

async function toolsFit(page) {
  await page.locator("#tab-moves").click();
  await page.evaluate(() => window.hmr.setPose({ clip: "squat" }));
  await turnByKey(page);
  await page.locator(".view-tools > .previous").waitFor();
  const names = [".stage", ".rail", ".view-axes", ".view-tools", ".transport"];
  for (const [width, height, full] of [
    [640, 400],
    [640, 680],
    [900, 353],
    [900, 557],
    [1280, 800],
    [1280, 800, true],
    [640, 400, true],
    [640, 293, true],
  ]) {
    if (full && !names.includes(".corner")) {
      await page.evaluate(() => Object.defineProperty(document, "fullscreenEnabled", { value: false }));
      await page.locator(".view-tools .full-screen > .rail-button").click();
      await page.locator(".rail .fold").click();
      names.push(".corner");
    }
    await page.setViewportSize({ width, height });
    await drawn(page);
    const [stage, ...tools] = await page.evaluate(
      (names) =>
        names.map((name) => {
          const { left, top, right, bottom } = document.querySelector(name).getBoundingClientRect();
          return { name, left, top, right, bottom };
        }),
      names,
    );
    const over = (a, b) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
    for (const [i, tool] of tools.entries()) {
      const other = tools.slice(i + 1).find((o) => over(tool, o));
      if (other || tool.bottom > stage.bottom)
        throw new Error(`${tool.name} does not fit ${other?.name ?? "the stage"} in a window of ${width} by ${height}`);
    }
  }
}

const whole = (page) =>
  page
    .waitForFunction(() => {
      const { position, target, fov } = window.hmr.state().camera;
      const minus = (a, b) => a.map((v, i) => v - b[i]);
      const dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0);
      const unit = (a) => a.map((v) => v / Math.hypot(...a));
      const [x, y, z] = unit(minus(target, position));
      const right = unit([-z, 0, x]);
      const up = [-right[2] * y, right[2] * x - right[0] * z, right[0] * y];
      const { clientWidth, clientHeight } = document.querySelector("#view");
      const tall = Math.tan((fov * Math.PI) / 360);
      const wide = (tall * clientWidth) / clientHeight;
      return window.hmr.skinnedPositions("bones").every((point) => {
        const from = minus(point, position);
        const far = dot(from, [x, y, z]);
        return Math.abs(dot(from, right)) < far * wide && Math.abs(dot(from, up)) < far * tall;
      });
    })
    .then(
      () => true,
      () => false,
    );

async function shadesFigure(page) {
  const draw = (shading, compare) =>
    page.evaluate(
      async ([shading, compare]) => {
        const { hmr } = window;
        hmr.setCompare(compare);
        await hmr.setPose({ pose: "stand" });
        await hmr.setState({ scene: { floor: "off", background: "plain", centre: "off", shading } });
        hmr.setView({ azimuth: 190, elevation: 8, center: [0, 1.15, 0], height: 0.8 });
        hmr.render();
        const { width, height } = document.querySelector("#view");
        const copy = Object.assign(document.createElement("canvas"), { width, height }).getContext("2d");
        copy.drawImage(document.querySelector("#view"), 0, 0);
        const { data } = copy.getImageData(0, 0, width, height);
        window.pictures = { ...window.pictures, [shading]: { data, width } };
      },
      [shading, compare],
    );
  const compared = (from, to) =>
    page.evaluate(
      ([from, to]) => {
        const { baked, fine } = window.pictures;
        const pairs = [];
        for (let i = 0; i < baked.data.length; i += 4) {
          const x = ((i / 4) % baked.width) / baked.width;
          if (x < from || x >= to) continue;
          const [r, g, b] = baked.data.subarray(i, i + 3);
          if (r === 0xe9 && g === 0xeb && b === 0xee) continue;
          pairs.push([g, fine.data[i + 1]]);
        }
        const mean = (of) => of.reduce((sum, v) => sum + v, 0) / of.length;
        const [a, b] = [mean(pairs.map((p) => p[0])), mean(pairs.map((p) => p[1]))];
        const along = (f) => mean(pairs.map(f));
        const spread = Math.sqrt(along((p) => (p[0] - a) ** 2) * along((p) => (p[1] - b) ** 2));
        return {
          brightness: b / a,
          changed: along((p) => +(Math.abs(p[0] - p[1]) > 6)),
          alike: along((p) => (p[0] - a) * (p[1] - b)) / spread,
        };
      },
      [from, to],
    );
  for (const [compare, ...panes] of [
    [false, [0, 1]],
    [true, [0, 0.5], [0.5, 1]],
  ]) {
    for (const shading of ["baked", "fine"]) await draw(shading, compare);
    for (const [from, to] of panes) {
      const is = await compared(from, to);
      if (!(Math.abs(is.brightness - 1) <= 0.03 && is.changed >= 0.15 && is.alike >= 0.94))
        throw new Error(
          `the shade on the figure${compare ? `, pane from ${from},` : ""} is off: ${JSON.stringify(is)}`,
        );
    }
  }
  await page.evaluate(() => window.hmr.setCompare(false));
}

async function tour(page, rows) {
  await page.mouse.click(...(await belly(page)));
  if (!(await page.evaluate(() => window.hmr.state().highlight.length))) throw new Error("a click picked no muscle");
  await turnOver(page);
  await changeBody(page);
  await page.locator(":is(.view-tools .reset > .rail-button, .stage > .reset)").click();
  let shown = 0;
  for (const tab of await page.locator(".tabs button").all()) {
    await tab.click();
    const folded = page.locator('.shelf-head[aria-expanded="false"]');
    while (await folded.count()) await folded.first().click();
    const none = page.locator(".shelf-head.flat");
    if (await none.count()) throw new Error(await none.first().getAttribute("aria-label"));
    for (const row of (await page.locator(".choice").all()).slice(0, rows)) {
      await row.click();
      const { id, kind } = await row.evaluate((e) => ({ ...e.dataset }));
      const answer = await page.waitForFunction(
        ([id, kind]) => {
          const { pose, clip } = window.hmr.state();
          if ((kind === "clip" ? clip?.name : pose) === id) return "shown";
          const why = document.querySelector(`.choice[data-id="${id}"]`)?.getAttribute("aria-describedby");
          return why && document.getElementById(why)?.textContent.trim();
        },
        [id, kind],
      );
      const said = await answer.jsonValue();
      if (said !== "shown") throw new Error(said);
      for (const time of kind === "clip" ? [0, 0.5, 1, 2, 1e3] : [null]) {
        if (time !== null) await page.evaluate((request) => window.hmr.setPose(request), { clip: id, time });
        if (!(await whole(page))) throw new Error(`${id} is cut by an edge of the picture`);
      }
      shown++;
    }
  }
  if (!shown) throw new Error("no pose or clip is listed");
  await page.locator("#tab-joints").click();
  await page.locator(".legend .side").first().click();
  await page.locator(".inspector .range").first().waitFor();
  return `${shown} poses and clips`;
}

for (const { name, rows, ...screen } of SCREENS) {
  const { page, errors, close } = await openViewer(screen);
  try {
    const focused = await page.evaluate(() => document.activeElement.id);
    if (focused !== (screen.touch ? "" : "view")) throw new Error(`the focus is on "${focused}" at the start`);
    if (screen.touch) await wayBack(page, turnByFinger, 0.9);
    else {
      await wayBack(page, turnByKey, 0);
      await keysAtOnce(page);
      await page.evaluate(() => window.hmr.setPose({ pose: "stand" }));
      await stepsBack(page);
      await knobsLead(page);
    }
    const shown = await tour(page, rows);
    if (!screen.touch) {
      await shadesFigure(page);
      await listFollows(page);
      await toolsFit(page);
      await startsAsLeft(page);
    }
    if (errors.length) throw new Error(errors.join("\n"));
    console.log(`${name}: every tab, ${shown}, no error`);
  } finally {
    await close();
  }
}
