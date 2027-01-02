import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";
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
  execFileSync(process.execPath, [viteJs, "build", "--logLevel", "warn"], {
    cwd: join(root, "viewer"),
    stdio: "inherit",
  });
  writeFileSync(stamp, key);
  return true;
}

const SAME_ICON_EDGES_EVERY_RUN = "--disable-partial-raster";
export const CHROMIUM_ARGS =
  process.platform === "darwin" && process.env.PIPELINE_GPU !== "0"
    ? ["--use-angle=metal", "--ignore-gpu-blocklist", SAME_ICON_EDGES_EVERY_RUN]
    : ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"];

export async function openBrowser({
  viewport = { width: 1280, height: 800 },
  scale = 1,
  touch = false,
  motion = false,
  query = "",
  body = bodies.body,
  launch = { args: CHROMIUM_ARGS },
} = {}) {
  if (!process.env.VIEWER_BUILT) ensureBuilt();
  const { server, port } = await startServer(0, join(root, "viewer", "dist"));
  const browser = await chromium.launch(launch).catch((problem) => {
    server.close();
    throw problem;
  });
  const asked = new URLSearchParams(query);
  asked.set("body", body);
  const url = `http://localhost:${port}/?${asked}`;
  const errors = [];
  async function newPage() {
    const page = await browser.newPage({
      viewport,
      deviceScaleFactor: scale,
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
      try {
        await browser.close();
      } finally {
        server.close();
      }
    },
  };
}

export const drawn = (page) =>
  page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));

const devtools = new WeakMap();

export async function picture(page) {
  if (!devtools.has(page)) devtools.set(page, await page.context().newCDPSession(page));
  const onlyPlaywrightKnowsTheSize = await page.evaluate(() => {
    document.activeElement?.style.setProperty("caret-color", "transparent", "important");
    return document.fonts.ready.then(() => devicePixelRatio !== 1 || !!document.fullscreenElement);
  });
  if (onlyPlaywrightKnowsTheSize) return page.screenshot();
  const { data } = await devtools.get(page).send("Page.captureScreenshot", { format: "png", optimizeForSpeed: true });
  return Buffer.from(data, "base64");
}

export async function knobAt(page, side) {
  const { x, y, width, height } = await page.locator(`.view-axes .knob.${side}`).boundingBox();
  return [x + width / 2, y + height / 2];
}

export async function openViewer(options = {}) {
  const { newPage, errors, close } = await openBrowser(options);
  try {
    return { page: await newPage(), errors, close };
  } catch (problem) {
    await close().catch(() => {});
    throw problem;
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const rebuilt = ensureBuilt();
  console.log(rebuilt ? "viewer built" : "viewer bundle unchanged (assets synced)");
}
