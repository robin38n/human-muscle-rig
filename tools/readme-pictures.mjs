// The README's pictures, made from the built model through the viewer: the banner, one figure for each feature with
// its word under it, and the viewer with its interface on a computer and on a phone; and the banner's row again at 2:1,
// the repository's social preview. Run after `pipeline all`, when the model has changed.
// Usage: node tools/readme-pictures.mjs [--out docs/img]
import { readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { BODIES, filesOf } from "./body.mjs";
import { drawn, openViewer, root } from "./viewer-session.mjs";

// The banner's figures, left to right, all at one scale. pose, or clip and time in seconds, or angles (an own pose,
// named as in a motion file, with root: where its root goes, since only a known pose is set on the floor); view: azimuth and elevation in degrees, as in rig/shots.yaml; highlight: groups or
// structure ids, an id without _r or _l for both sides; mode and the veil's opacity; use: the muscles the pose or
// clip uses, coloured by role; stretched: what the pose stretches.
const FOLD = {
  root: { flexion: 100 },
  thigh_r: { flexion: 100 },
  thigh_l: { flexion: 100 },
  spine_01: { flexion: 14 },
  spine_02: { flexion: 14 },
  spine_03: { flexion: 12 },
  spine_04: { flexion: 10 },
  spine_05: { flexion: 8 },
  neck_01: { flexion: 6 },
  neck_02: { flexion: 6 },
  upper_arm_r: { flexion: 160 },
  upper_arm_l: { flexion: 160 },
  forearm_r: { flexion: 8 },
  forearm_l: { flexion: 8 },
};
const FIGURES = [
  { word: "Anatomy", view: [20, 5] },
  { word: "Highlight", view: [205, 5], highlight: ["traps", "lats", "upper_back", "lower_back"] },
  { word: "Activation", pose: "planche", view: [55, 18], use: true, stretched: true },
  { word: "Poses", pose: "handstand", view: [30, 8] },
  { word: "Stretch", angles: FOLD, root: [0, 1, -0.95], view: [205, 10], stretched: true },
  { word: "X-ray", view: [195, 5], mode: "xray", opacity: 0.55, highlight: ["lower_back"] },
];

// The banner: its width, the scale of the figures, the margin round them, the words' size and colour (the viewer's
// typeface, --ink-2), and the most bytes of the JPEG.
const BANNER = { file: "banner.jpg", width: 2000, pxPerMetre: 270, margin: 64, word: 28, ink: "#4a525c", bytes: 300e3 };

// The repository's social preview, set by hand in its settings on GitHub (1280 x 640): the banner's row, smaller, in
// the middle of a fixed height.
const SOCIAL = { ...BANNER, file: "social-preview.jpg", width: 1280, height: 640, pxPerMetre: 210, word: 22 };

// The viewer as a first visit sees it in the light theme. On a computer: a pose chosen in the Stills tab, framed by
// "Reset view" and the camera turned round it by `turn` degrees, In use on and its legend. On a phone beside it: a
// muscle highlighted, which gets its name. Both in one picture, as high as each other.
const VIEWER = { file: "viewer.jpg", width: 2000, margin: 48, scale: 2, bytes: 300e3 };
const COMPUTER = { window: [1100, 700], pose: "plank", turn: 50, use: true };
const PHONE = { window: [390, 780], highlight: ["rectus_femoris_r"] };

// Each figure is rendered alone on a square canvas of RENDER pixels that shows RENDER_METRES round CENTRE, cropped to
// what it draws and scaled to the banner.
const RENDER = 1800;
const RENDER_METRES = 3.6;
const CENTRE = [0, 1.0, 0];

const outArg = process.argv.indexOf("--out");
const out = resolve(root, outArg > 0 ? process.argv[outArg + 1] : "docs/img");
process.env.VIEWER_LIBRARY = ""; // the examples only, never a library the checkout links (read when the viewer is built)

const shown = filesOf(BODIES[0]); // the pictures show the male figure
const meta = JSON.parse(readFileSync(join(root, shown.dist, `${shown.name}.json`), "utf8"));
const cellOf = new Map(meta.structures.map((s) => [s.id, s.cell]));
const groups = new Map(meta.groups.map((g) => [g.id, g.structures]));
function cells(names = []) {
  const ids = names.flatMap((n) => groups.get(n) ?? (cellOf.has(n) ? [n] : [`${n}_r`, `${n}_l`]));
  const missing = ids.filter((id) => !cellOf.has(id));
  if (missing.length) throw new Error(`no such structure: ${missing.join(", ")}`);
  return ids.map((id) => cellOf.get(id));
}
const font = (weight) =>
  readFileSync(
    join(root, `viewer/node_modules/@fontsource/ibm-plex-sans/files/ibm-plex-sans-latin-${weight}-normal.woff2`),
  ).toString("base64");

const { page, errors, close } = await openViewer({ viewport: { width: RENDER, height: RENDER } });
try {
  // ---- the banner
  await page.evaluate(() => window.hmr.setUiVisible(false)); // the reference picture: light, no floor, plain
  const shots = [];
  for (const f of FIGURES) {
    await page.evaluate(
      async ({ f, highlight, height, center }) => {
        const { hmr } = window;
        if (f.angles) await hmr.setState({ pose: null, clip: null, angles: f.angles, rootTranslation: f.root });
        else await hmr.setPose({ clip: f.clip ?? null, time: f.time ?? 0, pose: f.pose ?? null });
        hmr.setMode(f.mode ?? "normal", f.opacity ?? 0.22);
        hmr.setHighlight(highlight);
        hmr.setUseShown(!!f.use);
        hmr.setStretchShown(!!f.stretched);
        hmr.setView({ azimuth: f.view[0], elevation: f.view[1], center, height });
        hmr.render();
      },
      { f, highlight: cells(f.highlight), height: RENDER_METRES, center: CENTRE },
    );
    shots.push((await page.locator("canvas").screenshot()).toString("base64"));
  }
  const sheet = await page.context().browser().newPage();
  const rows = await sheet.evaluate(
    async ({ shots, words, font, perMetre, specs }) => {
      const face = new FontFace("Plex", `url(data:font/woff2;base64,${font})`, { weight: "500" });
      document.fonts.add(await face.load());
      const images = await Promise.all(
        shots.map(
          (png) =>
            new Promise((done, fail) => {
              const img = new Image();
              img.onload = () => done(img);
              img.onerror = fail;
              img.src = `data:image/png;base64,${png}`;
            }),
        ),
      );
      // each figure's box: what differs from the stage colour of the corner
      let stage;
      const boxes = images.map((img, i) => {
        const c = new OffscreenCanvas(img.width, img.height).getContext("2d");
        c.drawImage(img, 0, 0);
        const d = c.getImageData(0, 0, img.width, img.height).data;
        stage = [d[0], d[1], d[2]];
        let [x0, y0, x1, y1] = [img.width, img.height, -1, -1];
        for (let y = 0; y < img.height; y++)
          for (let x = 0; x < img.width; x++) {
            const k = (y * img.width + x) * 4;
            if (Math.abs(d[k] - stage[0]) + Math.abs(d[k + 1] - stage[1]) + Math.abs(d[k + 2] - stage[2]) > 6) {
              x0 = Math.min(x0, x);
              x1 = Math.max(x1, x);
              y0 = Math.min(y0, y);
              y1 = Math.max(y1, y);
            }
          }
        if (x1 < 0) throw new Error(`${words[i]}: nothing drawn`);
        if (x0 === 0 || y0 === 0 || x1 === img.width - 1 || y1 === img.height - 1)
          throw new Error(`${words[i]}: the figure is cut at the edge of its render`);
        return { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 };
      });
      // each picture: the figures on one floor line, the gaps between them equal, the words under them
      return specs.map((b) => {
        const scale = b.pxPerMetre / perMetre;
        const widths = boxes.map((box) => box.w * scale);
        const gap = (b.width - 2 * b.margin - widths.reduce((a, w) => a + w, 0)) / (images.length - 1);
        if (gap < b.margin / 2)
          throw new Error(`${b.file}: the figures do not fit: ${Math.round(gap)} px between them`);
        const tall = Math.max(...boxes.map((box) => box.h * scale));
        const own = Math.round(b.margin + tall + b.word * 2.6 + b.margin * 0.6);
        if (b.height < own) throw new Error(`${b.file}: the row is ${own - b.height} px too tall`);
        const canvas = document.createElement("canvas");
        canvas.width = b.width;
        canvas.height = b.height ?? own;
        const floor = b.margin + tall + Math.round((canvas.height - own) / 2); // a set height: the row in its middle
        const c = canvas.getContext("2d");
        c.fillStyle = `rgb(${stage.join(",")})`;
        c.fillRect(0, 0, canvas.width, canvas.height);
        c.imageSmoothingQuality = "high";
        c.font = `500 ${b.word}px Plex`;
        c.fillStyle = b.ink;
        c.textAlign = "center";
        let x = b.margin;
        images.forEach((img, i) => {
          const box = boxes[i];
          const [w, h] = [box.w * scale, box.h * scale];
          c.drawImage(img, box.x, box.y, box.w, box.h, x, floor - h, w, h);
          c.fillText(words[i], x + w / 2, floor + b.word * 1.9);
          x += w + gap;
        });
        // the best JPEG within the bytes allowed
        for (let q = 0.95; q > 0.5; q -= 0.01) {
          const url = canvas.toDataURL("image/jpeg", q);
          if ((url.length - 23) * 0.75 <= b.bytes) return { file: b.file, url, q, size: [canvas.width, canvas.height] };
        }
        throw new Error(`${b.file} does not fit its bytes`);
      });
    },
    {
      shots,
      words: FIGURES.map((f) => f.word),
      font: font(500),
      perMetre: RENDER / RENDER_METRES,
      specs: [BANNER, SOCIAL],
    },
  );
  for (const row of rows) {
    const made = join(out, row.file);
    writeFileSync(made, Buffer.from(row.url.split(",")[1], "base64"));
    console.log(`${made}: ${row.size.join("x")}, quality ${row.q.toFixed(2)}`);
  }

  // ---- the viewer
  const browser = page.context().browser();
  async function visit({ window: [width, height] }, device = {}) {
    const context = await browser.newContext({
      viewport: { width, height },
      deviceScaleFactor: VIEWER.scale,
      colorScheme: "light",
      locale: "en-US",
      ...device,
    });
    const ui = await context.newPage();
    ui.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
    await ui.goto(page.url());
    await ui.evaluate(() => window.hmr.ready);
    return ui;
  }

  const computer = await visit(COMPUTER);
  await computer.locator("#tab-poses").click();
  await computer.evaluate((v) => window.hmr.setState({ pose: v.pose, use: v.use }), COMPUTER);
  await computer.locator(".choices .choice[aria-selected=true]").scrollIntoViewIfNeeded();
  await computer.locator(".rail .reset > .rail-button").click(); // the pose framed
  await computer.evaluate(async (turn) => {
    const { camera } = window.hmr.state();
    const [c, s] = [Math.cos((turn * Math.PI) / 180), Math.sin((turn * Math.PI) / 180)];
    const [x, z] = [camera.position[0] - camera.target[0], camera.position[2] - camera.target[2]];
    const position = [camera.target[0] + x * c + z * s, camera.position[1], camera.target[2] - x * s + z * c];
    await window.hmr.setState({ camera: { ...camera, position } });
  }, COMPUTER.turn);
  await computer.mouse.move(0, 0); // off the panel and the rail, where it would leave a hover or a label
  await drawn(computer);

  const phone = await visit(PHONE, { isMobile: true, hasTouch: true });
  await phone.evaluate((lit) => window.hmr.setHighlight(lit), cells(PHONE.highlight));
  await drawn(phone);

  const screens = [];
  for (const [ui, { window: size }] of [
    [computer, COMPUTER],
    [phone, PHONE],
  ]) {
    screens.push({ png: (await ui.screenshot()).toString("base64"), aspect: size[0] / size[1] });
  }
  const { width, margin } = VIEWER;
  const tall = Math.floor((width - 3 * margin) / screens.reduce((sum, { aspect }) => sum + aspect, 0));
  const both = await browser.newPage({ viewport: { width, height: tall + 2 * margin } });
  await both.setContent(`<style>
    body { display: flex; justify-content: space-between; margin: 0; padding: ${margin}px; background: #fff }
    img { height: ${tall}px; border-radius: 18px; box-shadow: 0 0 0 1.5px rgb(28 33 38 / 0.14), 0 10px 30px rgb(28 33 38 / 0.16) }
  </style>${screens.map(({ png }) => `<img src="data:image/png;base64,${png}">`).join("")}`);
  await both.waitForFunction(() => [...document.images].every((img) => img.complete));
  let quality = 95;
  let jpeg;
  for (; quality > 50; quality -= 2) {
    jpeg = await both.screenshot({ type: "jpeg", quality });
    if (jpeg.length <= VIEWER.bytes) break;
  }
  if (jpeg.length > VIEWER.bytes) throw new Error("the viewer's picture does not fit its bytes");
  const viewerFile = join(out, VIEWER.file);
  writeFileSync(viewerFile, jpeg);
  console.log(`${viewerFile}: ${width}x${tall + 2 * margin}, quality ${quality}`);
} finally {
  await close();
}
if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
