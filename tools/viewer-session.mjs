// Shared by the viewer tools: build the viewer, serve viewer/dist/, open it in headless Chromium.
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { chromium } from "playwright";
import * as bodies from "./body.mjs";
import { startServer } from "./serve.mjs";

export const root = join(dirname(fileURLToPath(import.meta.url)), "..");

// Copy the model and build the viewer every time a tool opens it: a stale copy or build would silently test old code.
// A caller that runs several tools in a row builds it once first (`node tools/viewer-session.mjs`) and sets
// VIEWER_BUILT=1 for them (pipeline/runtime.py).
export function ensureBuilt() {
  execFileSync("node", [join(root, "tools", "viewer-assets.mjs")], { stdio: "inherit" });
  const vite = join(root, "viewer", "node_modules", ".bin", "vite");
  execFileSync(vite, ["build", "--logLevel", "warn"], { cwd: join(root, "viewer"), stdio: "inherit" });
}

// WebGL in headless Chromium needs the software (SwiftShader) rasteriser on machines without a usable GPU.
const CHROMIUM_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"];

// Opens the viewer on a body, by default the one the tools work on. Returns { page, errors, close }. `errors` collects
// page errors and console errors.
export async function openViewer({ viewport = { width: 1280, height: 800 }, query = "", body = bodies.body } = {}) {
  if (!process.env.VIEWER_BUILT) ensureBuilt();
  const { server, port } = await startServer(0, join(root, "viewer", "dist"));
  const browser = await chromium.launch({ args: CHROMIUM_ARGS });
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
  const errors = [];
  page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
  page.on("console", (m) => m.type() === "error" && errors.push(`console: ${m.text()}`));
  const asked = new URLSearchParams(query);
  asked.set("body", body);
  await page.goto(`http://localhost:${port}/?${asked}`);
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

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  ensureBuilt();
  console.log("viewer built");
}
