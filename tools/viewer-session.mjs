// Shared by the viewer tools: ensure build outputs exist, serve viewer/, open it in headless Chromium.
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { startServer } from "./serve.mjs";

export const root = join(dirname(fileURLToPath(import.meta.url)), "..");

// Refresh the vendored three.js and the model copies every time: both are cheap, and stale copies
// would silently test an old build.
function ensureBuilt() {
  for (const script of ["vendor-three.mjs", "viewer-assets.mjs"]) {
    execFileSync("node", [join(root, "tools", script)], { stdio: "inherit" });
  }
}

// WebGL in headless Chromium needs the software (SwiftShader) rasteriser on machines without a usable GPU.
const CHROMIUM_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"];

// Returns { page, errors, close }. `errors` collects page errors and console errors.
export async function openViewer({ viewport = { width: 1280, height: 800 }, query = "" } = {}) {
  ensureBuilt();
  const { server, port } = await startServer(0);
  const browser = await chromium.launch({ args: CHROMIUM_ARGS });
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
  const errors = [];
  page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
  page.on("console", (m) => m.type() === "error" && errors.push(`console: ${m.text()}`));
  await page.goto(`http://localhost:${port}/${query}`);
  await page.evaluate(() => window.hmr.ready);
  return {
    page,
    errors,
    async close() {
      await browser.close();
      server.close();
    },
  };
}
