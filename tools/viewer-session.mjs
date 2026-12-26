// Shared by the viewer tools: build the viewer, serve viewer/dist/, open it in headless Chromium.
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { chromium } from "playwright";
import * as bodies from "./body.mjs";
import { startServer } from "./serve.mjs";
import { syncAssets, syncDir } from "./viewer-assets.mjs";

export const root = join(dirname(fileURLToPath(import.meta.url)), "..");

const BUNDLE_INPUTS = [
  "viewer/src",
  "viewer/index.html",
  "viewer/vite.config.ts",
  "viewer/package.json",
  "viewer/tsconfig.json",
  "pnpm-lock.yaml",
];

function collectFiles(entry, out) {
  const full = join(root, entry);
  if (!existsSync(full)) return;
  const walk = (p) => {
    for (const item of readdirSync(p, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      if (item.name.startsWith(".") || item.name === "node_modules") continue;
      const child = join(p, item.name);
      if (item.isDirectory()) walk(child);
      else if (item.isFile() && !item.name.endsWith(".test.ts")) out.push(child);
    }
  };
  if (statSync(full).isDirectory()) walk(full);
  else out.push(full);
}

export function bundleKey() {
  const files = [];
  for (const entry of BUNDLE_INPUTS) collectFiles(entry, files);
  const hash = createHash("sha256");
  for (const f of files.sort()) {
    hash.update(relative(root, f).replaceAll("\\", "/"));
    hash.update("\0");
    hash.update(readFileSync(f));
    hash.update("\0");
  }
  return hash.digest("hex");
}

// Sync the model and build the viewer when its bundle inputs changed; when the JS/CSS bundle is already fresh,
// skip `vite build` and only sync `viewer/public/{model,library}` into `viewer/dist/`.
// A caller that runs several tools in a row builds it once first (`node tools/viewer-session.mjs`) and sets
// VIEWER_BUILT=1 for them.
export function ensureBuilt() {
  syncAssets();
  const distDir = join(root, "viewer", "dist");
  const stamp = join(distDir, ".bundle.key");
  const key = bundleKey();
  const fresh =
    !process.env.PIPELINE_FRESH &&
    existsSync(join(distDir, "index.html")) &&
    existsSync(stamp) &&
    readFileSync(stamp, "utf8").trim() === key;
  if (fresh) {
    syncDir(join(root, "viewer", "public", "model"), join(distDir, "model"));
    syncDir(join(root, "viewer", "public", "library"), join(distDir, "library"));
    return false;
  }
  const viteJs = join(root, "viewer", "node_modules", "vite", "bin", "vite.js");
  if (existsSync(viteJs)) {
    execFileSync(process.execPath, [viteJs, "build", "--logLevel", "warn"], {
      cwd: join(root, "viewer"),
      stdio: "inherit",
    });
  } else {
    const vite = join(root, "viewer", "node_modules", ".bin", process.platform === "win32" ? "vite.cmd" : "vite");
    execFileSync(vite, ["build", "--logLevel", "warn"], {
      cwd: join(root, "viewer"),
      stdio: "inherit",
      shell: process.platform === "win32",
    });
  }
  mkdirSync(distDir, { recursive: true });
  writeFileSync(stamp, key);
  return true;
}

// On a Mac the graphics card draws, elsewhere (a machine at GitHub has none) and with PIPELINE_GPU=0 the software
// rasteriser. The two smooth edges differently: compare only pictures drawn by the same one. With partial raster the
// edges of an icon would depend on what was drawn there before.
const CHROMIUM_ARGS =
  process.platform === "darwin" && process.env.PIPELINE_GPU !== "0"
    ? ["--use-angle=metal", "--ignore-gpu-blocklist", "--disable-partial-raster"]
    : ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"];

// Opens a browser + local server ready to open one or more viewer pages in parallel. `touch`: as a phone or tablet does;
// `motion`: the figure and the view go from one place to the next as for a visitor, else they are there at once.
export async function openBrowser({
  viewport = { width: 1280, height: 800 },
  touch = false,
  motion = false,
  query = "",
  body = bodies.body,
} = {}) {
  if (!process.env.VIEWER_BUILT) ensureBuilt();
  const { server, port } = await startServer(0, join(root, "viewer", "dist"));
  const browser = await chromium.launch({ args: CHROMIUM_ARGS });
  const asked = new URLSearchParams(query);
  asked.set("body", body);
  const url = `http://localhost:${port}/?${asked}`;
  const errors = [];
  async function newPage() {
    const page = await browser.newPage({
      viewport,
      deviceScaleFactor: 1,
      isMobile: touch,
      hasTouch: touch,
      reducedMotion: motion ? "no-preference" : "reduce",
    });
    page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
    page.on("console", (m) => m.type() === "error" && errors.push(`console: ${m.text()}`));
    await page.goto(url);
    await page.evaluate(() => window.hmr.ready);
    return page;
  }
  return {
    newPage,
    errors,
    async close() {
      await browser.close();
      server.close();
    },
  };
}

// Resolves once the page shows what changed last: the viewer draws it in the next frame, its overlay follows that.
export const drawn = (page) =>
  page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));

const devtools = new WeakMap();

// The page as a PNG, to the pixel that of page.screenshot() in a quarter of its time: Playwright cannot tell Chromium
// to pack it quickly, which makes the file two thirds larger.
export async function picture(page) {
  if (!devtools.has(page)) devtools.set(page, await page.context().newCDPSession(page));
  const emulated = await page.evaluate(() => {
    document.activeElement?.style.setProperty("caret-color", "transparent", "important"); // a cursor in a field blinks
    return document.fonts.ready.then(() => devicePixelRatio !== 1 || !!document.fullscreenElement);
  });
  if (emulated) return page.screenshot(); // its session alone knows the density, and the viewport in full screen
  const { data } = await devtools.get(page).send("Page.captureScreenshot", { format: "png", optimizeForSpeed: true });
  return Buffer.from(data, "base64");
}

// Where the knob of the model's axes that is named after a side is on the page.
export async function knobAt(page, side) {
  const { x, y, width, height } = await page.locator(`.view-axes .knob.${side}`).boundingBox();
  return [x + width / 2, y + height / 2];
}

// Opens the viewer on a body, by default the one the tools work on. Returns { page, errors, close }. `errors` collects
// page errors and console errors.
export async function openViewer(options = {}) {
  const session = await openBrowser(options);
  const page = await session.newPage();
  return { page, errors: session.errors, close: session.close };
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const rebuilt = ensureBuilt();
  console.log(rebuilt ? "viewer built" : "viewer bundle unchanged (assets synced)");
}
