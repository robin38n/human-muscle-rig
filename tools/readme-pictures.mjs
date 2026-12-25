// The README's pictures, made from the built models through the viewer: the banner, one figure for each feature with
// its word under it; both bodies with what the model has over their bones; and the viewer with its interface on a
// computer and on a phone, in motion and still; and the banner's row again at 2:1, the repository's social preview. Run
// after `pipeline all` of both bodies, when a model has changed.
// Usage: node tools/readme-pictures.mjs [--out docs/img]
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { BODIES, filesOf } from "./body.mjs";
import { drawn, openViewer, root } from "./viewer-session.mjs";

// The banner's figures, left to right, all at one scale. pose, or clip and time in seconds, or angles (an own pose,
// named as in a motion file, with root: where its root goes, since only a known pose is set on the floor); view: azimuth and elevation in degrees, as in rig/shots.yaml; highlight: groups or
// structure ids, an id without _r or _l for both sides; mode and the veil's opacity; use: the muscles the pose or
// clip uses, coloured by role; stretched: what the pose stretches; body, the male one if left out, and layers, those
// shown, else what the viewer shows at first; head, with its face if left out.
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
  { word: "Highlight", head: "plain", view: [205, 5], highlight: ["traps", "lats", "upper_back", "lower_back"] },
  { word: "Activation", head: "plain", pose: "planche", view: [55, 18], use: true, stretched: true },
  { word: "Poses", head: "plain", pose: "handstand", view: [30, 8] },
  { word: "Stretch", head: "plain", angles: FOLD, root: [0, 1, -0.95], view: [205, 10], stretched: true },
  { word: "X-ray", head: "plain", view: [195, 5], mode: "xray", opacity: 0.55, highlight: ["lower_back"] },
];

const FLESH = ["muscles", "bones", "connective", "shell"];
const LAID_OVER = [
  { word: "Muscles", view: [25, 4], layers: FLESH },
  { word: "Skin", view: [25, 4], layers: ["skin", "face", "hair"] },
  { word: "Muscles", body: "female", view: [205, 4], layers: FLESH },
  { word: "Fat", body: "female", view: [205, 4], layers: ["fat", ...FLESH] },
  { word: "Skin", body: "female", view: [205, 4], layers: ["skin", "face", "hair"] },
];

// The banner: its width, the scale of the figures, the margin round them, the words' size and colour (the viewer's
// typeface, --ink-2), and the most bytes of the JPEG.
const BANNER = { file: "banner.jpg", width: 2000, pxPerMetre: 270, margin: 64, word: 28, ink: "#4a525c", bytes: 300e3 };

// The repository's social preview, set by hand in its settings on GitHub (1280 x 640): the banner's row, smaller, in
// the middle of a fixed height.
const SOCIAL = { ...BANNER, file: "social-preview.jpg", width: 1280, height: 640, pxPerMetre: 210, word: 22 };
const BOTH = { ...BANNER, file: "bodies.jpg" };

// The viewer as a first visit sees it in the light theme. On a computer: a pose chosen in the Stills tab, framed by
// "Reset view" and the camera turned round it by `turn` degrees, In use on and its legend. On a phone beside it: a
// muscle highlighted, which gets its name. Both in one picture, as high as each other. It stands in for the moving one
// where a visitor asks for less motion.
const VIEWER = { file: "viewer.jpg", width: 2000, scale: 2, bytes: 300e3 };
const COMPUTER = { window: [1100, 700], pose: "plank", turn: 50, use: true };
const PHONE = { window: [390, 780], highlight: ["rectus_femoris_r"] };

// The same two in motion, a loop. On the computer a clip plays `times` over with In use on, while the camera swings by
// `swing` degrees to either side, the figure `aside` metres left of the middle, clear of the legend; on the phone the
// figure turns once. Each frame shows for `step` ms, by which the page's own clock is moved on, so that every run draws
// the same frames.
const MOVING = {
  file: "viewer.avif",
  clip: "squat",
  times: 2,
  swing: 28,
  aside: 0.3,
  step: 80,
  quality: 70,
  bytes: 1.4e6,
};
const ENCODE = `
import sys
from pathlib import Path
from PIL import Image, ImageChops
folder, file, step, quality = sys.argv[1:]
frames = [Image.open(frame).convert("RGB") for frame in sorted(Path(folder).glob("*.png"))]
# the encoder rounds colour down, which turns the greys green: a step more of red and blue makes up for it
more = Image.new("RGB", frames[0].size, (1, 0, 1))
first, *rest = [ImageChops.add(frame, more) for frame in frames]
first.save(file, save_all=True, append_images=rest, duration=int(step), quality=int(quality), subsampling="4:4:4")
`;

// A camera turned by `degrees` round what it looks at, which stands `aside` metres left of the picture's middle.
function turned({ position, target, ...camera }, degrees, aside = 0) {
  const angle = (degrees * Math.PI) / 180;
  const [x, z] = [position[0] - target[0], position[2] - target[2]];
  const [dx, dz] = [x * Math.cos(angle) + z * Math.sin(angle), z * Math.cos(angle) - x * Math.sin(angle)];
  const [rx, rz] = [dz, -dx].map((d) => (d / Math.hypot(dx, dz)) * aside); // to the picture's right
  return {
    ...camera,
    position: [target[0] + dx + rx, position[1], target[2] + dz + rz],
    target: [target[0] + rx, target[1], target[2] + rz],
  };
}

// Each figure is rendered alone on a square canvas of RENDER pixels that shows RENDER_METRES round CENTRE, cropped to
// what it draws and scaled to the banner.
const RENDER = 1800;
const RENDER_METRES = 3.6;
const CENTRE = [0, 1.0, 0];

const outArg = process.argv.indexOf("--out");
const out = resolve(root, outArg > 0 ? process.argv[outArg + 1] : "docs/img");
process.env.VIEWER_LIBRARY = ""; // the examples only, never a library the checkout links (read when the viewer is built)

const shown = filesOf(BODIES[0]); // the banner and the viewer show the male figure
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

// Each of `figures` alone on `page`, a viewer of their body: PNGs.
async function drawnAlone(page, figures) {
  await page.evaluate(() => window.hmr.setUiVisible(false)); // the reference picture: light, no floor, plain
  const shots = [];
  for (const f of figures) {
    await page.evaluate(
      async ({ f, highlight, height, center }) => {
        const { hmr } = window;
        if (f.angles) await hmr.setState({ pose: null, clip: null, angles: f.angles, rootTranslation: f.root });
        else await hmr.setPose({ clip: f.clip ?? null, time: f.time ?? 0, pose: f.pose ?? null });
        const ids = Object.keys(hmr.state().layers);
        hmr.setHead(f.head ?? "face");
        if (f.layers) hmr.setLayers(Object.fromEntries(ids.map((id) => [id, f.layers.includes(id)])));
        hmr.setMode(f.mode ?? "normal", f.opacity ?? 0.22);
        hmr.setHighlight(highlight);
        hmr.setUseShown(!!f.use);
        hmr.setStretchShown(!!f.stretched);
        hmr.setView({ azimuth: f.view[0], elevation: f.view[1], center, height });
        hmr.render();
      },
      { f, highlight: cells(f.highlight), height: RENDER_METRES, center: CENTRE },
    );
    await drawn(page);
    shots.push((await page.locator("canvas").screenshot()).toString("base64"));
  }
  return shots;
}

// The `figures`, drawn as `shots`, in a row with their words under them, as each of `specs` asks.
async function inRows(sheet, figures, shots, specs) {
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
      words: figures.map((f) => f.word),
      font: font(500),
      perMetre: RENDER / RENDER_METRES,
      specs,
    },
  );
  for (const row of rows) {
    const made = join(out, row.file);
    writeFileSync(made, Buffer.from(row.url.split(",")[1], "base64"));
    console.log(`${made}: ${row.size.join("x")}, quality ${row.q.toFixed(2)}`);
  }
}

const { page, errors, close } = await openViewer({ viewport: { width: RENDER, height: RENDER } });
try {
  // ---- the figures
  const sheet = await page.context().browser().newPage();
  await inRows(sheet, FIGURES, await drawnAlone(page, FIGURES), [BANNER, SOCIAL]);
  const shots = [];
  for (const body of BODIES) {
    const viewer = await openViewer({ viewport: { width: RENDER, height: RENDER }, body });
    try {
      shots.push(
        ...(await drawnAlone(
          viewer.page,
          LAID_OVER.filter((f) => (f.body ?? BODIES[0]) === body),
        )),
      );
    } finally {
      await viewer.close();
    }
  }
  await inRows(sheet, LAID_OVER, shots, [BOTH]);

  // ---- the viewer
  const browser = page.context().browser();
  async function visit({ window: [width, height] }, { clock = false, ...device } = {}) {
    const context = await browser.newContext({
      viewport: { width, height },
      deviceScaleFactor: VIEWER.scale,
      colorScheme: "light",
      locale: "en-US",
      reducedMotion: "reduce", // the view stands where it was asked to at once
      ...device,
    });
    if (clock) await context.clock.install();
    const ui = await context.newPage();
    ui.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
    await ui.goto(page.url());
    await ui.evaluate(() => window.hmr.ready);
    return ui;
  }
  const cameraOf = (ui) => ui.evaluate(() => window.hmr.state().camera);
  const look = (ui, camera) => ui.evaluate((camera) => window.hmr.setState({ camera }), camera);

  // the computer's screen and the phone's as they are now, side by side on `both`, `width` pixels wide
  const both = await browser.newPage();
  async function lay(screens, width) {
    const margin = Math.round(0.024 * width);
    const aspects = [COMPUTER, PHONE].map(({ window: [w, h] }) => w / h);
    const tall = Math.floor((width - 3 * margin) / (aspects[0] + aspects[1]));
    const images = [];
    for (const ui of screens) images.push((await ui.screenshot()).toString("base64"));
    await both.setViewportSize({ width, height: tall + 2 * margin });
    await both.setContent(`<style>
      body { display: flex; justify-content: space-between; margin: 0; padding: ${margin}px; background: #fff }
      img { height: ${tall}px; border-radius: 0.9vw; box-shadow: 0 0 0 0.075vw rgb(28 33 38 / 0.14), 0 0.5vw 1.5vw rgb(28 33 38 / 0.16) }
    </style>${images.map((png) => `<img src="data:image/png;base64,${png}">`).join("")}`);
    await both.waitForFunction(() => [...document.images].every((img) => img.complete));
    return [width, tall + 2 * margin].join("x");
  }

  const computer = await visit(COMPUTER);
  await computer.locator("#tab-poses").click();
  await computer.evaluate((v) => window.hmr.setState({ pose: v.pose, use: v.use }), COMPUTER);
  await computer.locator(".choices .choice[aria-selected=true]").scrollIntoViewIfNeeded();
  await computer.locator(".view-tools .reset > .rail-button").click(); // the pose framed
  await look(computer, turned(await cameraOf(computer), COMPUTER.turn));
  await computer.mouse.move(0, 0); // off the panel and the rail, where it would leave a hover or a label
  await drawn(computer);

  const phone = await visit(PHONE, { isMobile: true, hasTouch: true });
  await phone.evaluate((lit) => window.hmr.setHighlight(lit), cells(PHONE.highlight));
  await drawn(phone);

  const size = await lay([computer, phone], VIEWER.width);
  let quality = 95;
  let jpeg;
  for (; quality > 50; quality -= 2) {
    jpeg = await both.screenshot({ type: "jpeg", quality });
    if (jpeg.length <= VIEWER.bytes) break;
  }
  if (jpeg.length > VIEWER.bytes) throw new Error("the viewer's picture does not fit its bytes");
  const viewerFile = join(out, VIEWER.file);
  writeFileSync(viewerFile, jpeg);
  console.log(`${viewerFile}: ${size}, quality ${quality}`);

  // ---- the viewer in motion
  const playing = await visit(COMPUTER, { clock: true });
  await playing.clock.pauseAt((await playing.evaluate(() => Date.now())) + 1000);
  await playing.locator("#tab-moves").click();
  await playing.locator(`.choice[data-id="${MOVING.clip}"]`).click();
  await playing.locator(".rail .use > .rail-button").click();
  await playing.locator(".view-tools .reset > .rail-button").click();
  await playing.mouse.move(0, 0);
  const [framed, whole] = [await cameraOf(playing), await cameraOf(phone)];
  const { duration } = meta.clips.find(({ name }) => name === MOVING.clip);
  const frames = Math.round((duration * MOVING.times * 1000) / MOVING.step);
  const folder = mkdtempSync(join(tmpdir(), "readme-pictures-"));
  try {
    let moving;
    for (let i = 0; i < frames; i++) {
      await look(playing, turned(framed, MOVING.swing * Math.sin((i / frames) * 2 * Math.PI), MOVING.aside));
      await look(phone, turned(whole, (i / frames) * 360));
      await playing.clock.runFor(MOVING.step);
      await drawn(phone);
      moving = await lay([playing, phone], VIEWER.width);
      await both.screenshot({ path: join(folder, `${String(i).padStart(4, "0")}.png`) });
    }
    const movingFile = join(out, MOVING.file);
    const settings = [folder, movingFile, MOVING.step, MOVING.quality].map(String);
    execFileSync("uv", ["run", "python", "-c", ENCODE, ...settings], { cwd: root, stdio: "inherit" });
    const { size: bytes } = statSync(movingFile);
    if (bytes > MOVING.bytes) throw new Error(`the moving picture takes ${bytes} bytes, more than ${MOVING.bytes}`);
    console.log(`${movingFile}: ${moving}, ${frames} frames, ${(bytes / 1e6).toFixed(2)} MB`);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
} finally {
  await close();
}
if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
