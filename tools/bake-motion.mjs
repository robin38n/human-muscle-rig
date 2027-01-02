import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { BODIES, filesOf, motionOf, root } from "./body.mjs";
import { BAKED, SKELETON, forgetOthers, isMotion, replaceable } from "./library.mjs";

const source = motionOf(BODIES[0]);
const files = readdirSync(source).filter((f) => f.endsWith(".json") && isMotion(join(source, f)));
const framesOf = (id, file) => replaceable(join(motionOf(id), basename(file, ".json")));
for (const id of BODIES) for (const file of files) framesOf(id, file);
const scratch = mkdtempSync(join(tmpdir(), "bake-motion-"));
const pipeline = (...args) =>
  execFileSync("uv", ["run", "python", "-m", "pipeline", ...args], { cwd: root, stdio: "inherit" });

function carried(id, file) {
  const out = join(scratch, id, "carried", file);
  pipeline("carry", join(source, file), "--body", id, "--out", out);
  return out;
}

try {
  for (const id of BODIES) {
    const { name, dist } = filesOf(id);
    mkdirSync(join(scratch, id));
    for (const file of files) {
      const out = join(scratch, id, basename(file, ".json"));
      const own = id === BODIES[0] ? join(source, file) : carried(id, file);
      pipeline("motion", own, "--body", id, "--out", out);
    }
    const { compatibility } = JSON.parse(readFileSync(join(root, dist, `${name}.json`), "utf8"));
    writeFileSync(join(scratch, id, SKELETON), `${compatibility.skeletonSha256}\n`);
  }
  for (const id of BODIES) {
    const folder = motionOf(id);
    const { name } = filesOf(id);
    mkdirSync(folder, { recursive: true });
    for (const file of files) {
      const out = join(scratch, id, basename(file, ".json"));
      if (id !== BODIES[0]) copyFileSync(join(out, "motion.json"), join(folder, file));
      const frames = framesOf(id, file);
      rmSync(frames, { recursive: true, force: true });
      mkdirSync(frames);
      const before = `${name}.clip.`;
      for (const f of readdirSync(out).filter((f) => f.startsWith(before) && f.endsWith(BAKED))) {
        copyFileSync(join(out, f), join(frames, f.slice(before.length)));
      }
    }
    forgetOthers(folder, new Set(files.map((file) => basename(file, ".json"))));
    copyFileSync(join(scratch, id, SKELETON), join(folder, SKELETON));
  }
} finally {
  rmSync(scratch, { recursive: true, force: true });
}
