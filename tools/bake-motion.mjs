// Bakes the repository's motion files (motion/*.json) on every body, so that the viewer plays their clips at once: the
// frames of each clip beside its file (motion/bars/pull_up.json.deflate), the files carried to a body other than the
// male one with theirs in a folder of its name (motion/female/), and the key of the skeleton each was baked on.
// Stops where a check of `pipeline motion` fails. Run it when the files or a body's skeleton changed.
// Usage: node tools/bake-motion.mjs   (needs the models of every body built)
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { BODIES, filesOf, motionOf } from "./body.mjs";
import { BAKED, SKELETON, isMotion } from "./library.mjs";

// Clips that fail a check on a body (what shows through, a muscle's volume, a hand in the floor): left out of its files
// until they pass.
const FAILING = {
  female: ["figure_four_stretch", "flag_lowering", "foam_roller_extension", "kick_up", "skin_the_cat"],
};

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const source = motionOf(BODIES[0]);
const files = readdirSync(source).filter((f) => f.endsWith(".json") && isMotion(join(source, f)));
const scratch = mkdtempSync(join(tmpdir(), "bake-motion-"));

// A motion file as a body gets it: less its failing clips, the steps only they take and the setups nothing else is on.
function forBody(id, file) {
  const { poses, clips, setups, ...rest } = JSON.parse(readFileSync(join(source, file), "utf8"));
  const pick = (all, keep) => Object.fromEntries(Object.entries(all).filter(([name, spec]) => keep(name, spec)));
  const played = pick(clips, (name) => !FAILING[id]?.includes(name));
  const steps = new Set(Object.values(played).flatMap(({ keys }) => keys.map(({ pose }) => pose)));
  const posed = pick(poses, (name, { step }) => !step || steps.has(name));
  const on = new Set([...Object.values(posed), ...Object.values(played)].map(({ setup }) => setup));
  const out = join(scratch, id, file);
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(
    out,
    JSON.stringify({ ...rest, poses: posed, clips: played, setups: pick(setups, (name) => on.has(name)) }),
  );
  return out;
}
try {
  for (const id of BODIES) {
    const folder = motionOf(id);
    const { name, dist } = filesOf(id);
    mkdirSync(folder, { recursive: true });
    for (const file of files) {
      const out = join(scratch, id, basename(file, ".json"));
      const args = ["run", "python", "-m", "pipeline", "motion", forBody(id, file), "--body", id, "--out", out];
      execFileSync("uv", args, { cwd: root, stdio: "inherit" });
      if (id !== BODIES[0]) copyFileSync(join(out, "motion.json"), join(folder, file));
      const frames = join(folder, basename(file, ".json"));
      rmSync(frames, { recursive: true, force: true });
      mkdirSync(frames);
      const before = `${name}.clip.`;
      for (const f of readdirSync(out).filter((f) => f.startsWith(before) && f.endsWith(BAKED))) {
        copyFileSync(join(out, f), join(frames, f.slice(before.length)));
      }
    }
    const { compatibility } = JSON.parse(readFileSync(join(root, dist, `${name}.json`), "utf8"));
    writeFileSync(join(folder, SKELETON), `${compatibility.skeletonSha256}\n`);
  }
} finally {
  rmSync(scratch, { recursive: true, force: true });
}
