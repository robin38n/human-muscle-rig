import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { build, dist, name } from "./body.mjs";
import { pruneShots, syncAssets } from "./viewer-assets.mjs";
import { CHROMIUM_ARGS, bundleKey, openBrowser, picture, root } from "./viewer-session.mjs";

const { values } = parseArgs({
  options: {
    out: { type: "string", default: `${build}/renders/web` },
    only: { type: "string", default: "" },
    fresh: { type: "boolean", default: Boolean(process.env.PIPELINE_FRESH) },
  },
});
const { only, fresh } = values;
const outDir = resolve(root, values.out);
const fixture = JSON.parse(readFileSync(join(root, build, "verify/shots.json"), "utf8"));
const metaPath = join(root, dist, `${name}.json`);
const meta = JSON.parse(readFileSync(metaPath, "utf8"));
const [width, height] = fixture.size;
const library = process.env.VIEWER_LIBRARY;
process.env.VIEWER_LIBRARY = "";

const examples = { pose: new Set(Object.keys(meta.poses)), clip: new Set(meta.clips.map((clip) => clip.name)) };
for (const shot of fixture.shots) {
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

function shotKey(shot) {
  const setupGlb = shot.setup && meta.setups?.[shot.setup]?.files?.glb;
  const setupPath = setupGlb ? join(root, dist, setupGlb) : "";
  return createHash("sha256")
    .update(
      JSON.stringify({
        shot,
        look,
        metaHash,
        glbHash: sha256(join(root, dist, meta.files.glb)),
        meshoptHash: sha256(join(root, dist, meta.files.glbMeshopt)),
        faceHash: meta.face ? sha256(join(root, dist, meta.face.files.glbMeshopt)) : "",
        setupHash: setupPath ? sha256(setupPath) : "",
        viewerHash,
        scriptHash,
        drawnBy: CHROMIUM_ARGS,
      }),
    )
    .digest("hex");
}

mkdirSync(outDir, { recursive: true });
const planned = [];
for (const shot of fixture.shots) {
  if (!shot.name.startsWith(only)) continue;
  const file = join(outDir, `${shot.name}.png`);
  const stamp = join(outDir, `${shot.name}.key`);
  const key = shotKey(shot);
  const cached = !fresh && existsSync(file) && existsSync(stamp) && readFileSync(stamp, "utf8").trim() === key;
  planned.push({ shot, file, stamp, key, cached });
}

if (!only) pruneShots(outDir, new Set(fixture.shots.map((shot) => shot.name)));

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
        const { shot, file, stamp } = item;
        await page.evaluate(
          async ({ shot, opacity }) => {
            const { hmr } = window;
            hmr.setMode(shot.mode, opacity);
            hmr.setHighlight(shot.highlightCells);
            hmr.setRoles(shot.roles ?? {});
            await hmr.setPose({ clip: shot.clip, time: shot.time, pose: shot.pose });
            hmr.setView({ ...shot.view, center: shot.frame.center, height: shot.frame.height });
            hmr.render();
          },
          { shot, opacity: fixture.xrayOpacity },
        );
        rmSync(stamp, { force: true });
        writeFileSync(file, await picture(page));
        rendered.push(item);
        console.log(`${shot.name.padEnd(18)} ${shot.mode.padEnd(8)} -> ${file}`);
      }
      await page.close();
    };
    await Promise.all(Array.from({ length: workers }, renderOne));
  } finally {
    await session.close();
    if (library === undefined) delete process.env.VIEWER_LIBRARY;
    else process.env.VIEWER_LIBRARY = library;
    syncAssets();
  }
}

if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
for (const { stamp, key } of rendered) writeFileSync(stamp, key);
console.log(`${planned.length} shots (${todo.length} rendered, ${kept} unchanged)`);
