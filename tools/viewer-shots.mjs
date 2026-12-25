// Render every shot of build/verify/shots.json with the web viewer: those of the full model, then the lighter
// model's (`lite` in the file), which the viewer shows with its switch. Unchanged shots are kept by content key.
// Usage: node tools/viewer-shots.mjs [--out build/renders/web] [--only prefix] [--fresh]
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { build, dist, name } from "./body.mjs";
import { pruneShots, syncAssets } from "./viewer-assets.mjs";
import { bundleKey, openBrowser, root } from "./viewer-session.mjs";

const outArg = process.argv.indexOf("--out");
const onlyArg = process.argv.indexOf("--only");
const only = onlyArg > 0 ? process.argv[onlyArg + 1] : null;
const fresh = process.argv.includes("--fresh") || Boolean(process.env.PIPELINE_FRESH);
const outDir = resolve(root, outArg > 0 ? process.argv[outArg + 1] : `${build}/renders/web`);
const fixture = JSON.parse(readFileSync(join(root, build, "verify/shots.json"), "utf8"));
const metaPath = join(root, dist, `${name}.json`);
const meta = JSON.parse(readFileSync(metaPath, "utf8"));
const [width, height] = fixture.size;
const groups = [
  ["full", fixture.shots],
  ["lite", fixture.lite ?? []],
];
const library = process.env.VIEWER_LIBRARY;
process.env.VIEWER_LIBRARY = ""; // the examples only: what changes in a library leaves every shot as it is

const examples = { pose: new Set(Object.keys(meta.poses)), clip: new Set(meta.clips.map((clip) => clip.name)) };
for (const shot of groups.flatMap(([, shots]) => shots)) {
  for (const [kind, known] of Object.entries(examples)) {
    if (!shot[kind] || known.has(shot[kind])) continue;
    console.error(`shot ${shot.name}: ${dist}/${name}.json has no ${kind} ${shot[kind]}`);
    process.exit(1);
  }
}

const hashCache = new Map();
function sha256(path) {
  if (!hashCache.has(path)) {
    hashCache.set(path, existsSync(path) ? createHash("sha256").update(readFileSync(path)).digest("hex") : "missing");
  }
  return hashCache.get(path);
}

const scriptHash = createHash("sha256")
  .update(
    JSON.stringify(
      [
        fileURLToPath(import.meta.url),
        join(root, "tools/viewer-session.mjs"),
        join(root, "tools/viewer-assets.mjs"),
        join(root, "tools/body.mjs"),
        join(root, "tools/serve.mjs"),
        join(root, "tools/library.mjs"),
      ].map((p) => sha256(p)),
    ),
  )
  .digest("hex");
const viewerHash = bundleKey();
const metaHash = sha256(metaPath);
const look = {
  size: fixture.size,
  highlightColor: fixture.highlightColor,
  roleColors: fixture.roleColors,
  xrayOpacity: fixture.xrayOpacity,
};

function shotKey(variant, shot) {
  const files = variant === "lite" ? meta.variants?.lite?.files : meta.files;
  const glbPath = files?.glb ? join(root, dist, files.glb) : "";
  const meshoptPath = files?.glbMeshopt ? join(root, dist, files.glbMeshopt) : "";
  const setupGlb = shot.setup && meta.setups?.[shot.setup]?.files?.glb;
  const setupPath = setupGlb ? join(root, dist, setupGlb) : "";
  return createHash("sha256")
    .update(
      JSON.stringify({
        variant,
        shot,
        look,
        metaHash,
        glbHash: glbPath ? sha256(glbPath) : "",
        meshoptHash: meshoptPath ? sha256(meshoptPath) : "",
        setupHash: setupPath ? sha256(setupPath) : "",
        viewerHash,
        scriptHash,
      }),
    )
    .digest("hex");
}

mkdirSync(outDir, { recursive: true });
const planned = [];
const listed = new Set();
for (const [variant, shots] of groups) {
  for (const shot of shots) {
    listed.add(shot.name);
    if (only && !shot.name.startsWith(only)) continue;
    const file = join(outDir, `${shot.name}.png`);
    const stamp = join(outDir, `${shot.name}.key`);
    const key = shotKey(variant, shot);
    const cached = !fresh && existsSync(file) && existsSync(stamp) && readFileSync(stamp, "utf8").trim() === key;
    planned.push({ variant, shot, file, stamp, key, cached });
  }
}

if (!only) pruneShots(outDir, listed);

const todo = planned.filter((item) => !item.cached);
const kept = planned.length - todo.length;
const rendered = [];
let errors = [];

if (todo.length > 0) {
  const jobsEnv = Number(process.env.PIPELINE_JOBS);
  const maxWorkers = Number.isFinite(jobsEnv) && jobsEnv >= 1 ? jobsEnv : Math.max(1, Math.floor(os.cpus().length / 2));
  const workers = todo.length >= 4 ? Math.min(4, maxWorkers, todo.length) : 1;
  const session = await openBrowser({ viewport: { width, height } });
  errors = session.errors;
  try {
    let cursor = 0;
    const renderOne = async () => {
      const page = await session.newPage();
      await page.evaluate(() => window.hmr.setUiVisible(false));
      while (cursor < todo.length) {
        const item = todo[cursor++];
        const { shot, variant, file, stamp } = item;
        await page.evaluate(
          async ({ shot, variant, opacity }) => {
            const { hmr } = window;
            hmr.setVariant(variant);
            hmr.setMode(shot.mode, opacity);
            hmr.setHighlight(shot.highlightCells);
            hmr.setRoles(shot.roles ?? {}); // structure ids with their intensity, by role
            await hmr.setPose({ clip: shot.clip, time: shot.time, pose: shot.pose });
            hmr.setView({ ...shot.view, center: shot.frame.center, height: shot.frame.height });
            hmr.render();
          },
          { shot, variant, opacity: fixture.xrayOpacity },
        );
        rmSync(stamp, { force: true });
        await page.locator("canvas").screenshot({ path: file });
        rendered.push(item);
        console.log(`${shot.name.padEnd(18)} ${variant.padEnd(4)} ${shot.mode.padEnd(8)} -> ${file}`);
      }
      await page.close();
    };
    await Promise.all(Array.from({ length: workers }, renderOne));
  } finally {
    await session.close();
    if (library === undefined) delete process.env.VIEWER_LIBRARY;
    else process.env.VIEWER_LIBRARY = library;
    syncAssets(); // a viewer that `pnpm viewer` serves beside this has its library again
  }
}

if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
// Stamp shots only after the whole batch succeeded with no page/console errors
for (const { stamp, key } of rendered) writeFileSync(stamp, key);
console.log(`${planned.length} shots (${todo.length} rendered, ${kept} unchanged)`);
