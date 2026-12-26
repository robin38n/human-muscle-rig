// Bakes the repository's motion files (motion/*.json) on every body, so that the viewer plays their clips at once: the
// frames of each clip beside its file (motion/bars/pull_up.json.deflate), the files carried to a body other than the
// male one with theirs in a folder of its name (motion/female/), and the key of the skeleton each was baked on.
// Stops where a check of `pipeline motion` fails. Run it when the files or a body's skeleton changed.
// Usage: node tools/bake-motion.mjs   (needs the models of every body built)
import { execFileSync, spawnSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { BODIES, filesOf, motionOf } from "./body.mjs";
import { BAKED, SKELETON, isMotion } from "./library.mjs";

// Clips that fail a check on a body (what shows through, a muscle's volume, a hand in the floor): left out of its files
// until they pass.
const FAILING = { female: ["skin_the_cat"] };

// Clips through whose muscles a little more shows on a body than the see-through check allows (0.16 % of the rays), looked
// at from all sides and kept: [clip, the most that may show, in %].
const SHOWING = {
  female: [
    ["flag_lowering", 0.2],
    ["kick_up", 0.21],
  ],
};

// What the poses carried to a body take on top so that their clips pass there: [poses, joints, degrees by rotation].
const TURNED = {
  female: [
    [/^foam_roller_extension_[12]$/, ["upper_arm_r", "upper_arm_l"], { flexion: 3, rotation: 3 }],
    [/^foam_roller_extension_[12]$/, ["hand_r", "hand_l"], { flexion: -3 }],
    [/^foam_roller_extension_[12]$/, ["neck_01", "neck_02", "head"], { flexion: 0.5 }],
  ],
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

// The file as `pipeline carry` writes it for a body, with what its poses take on top.
function carried(id, file) {
  const out = join(scratch, id, "carried", basename(file));
  execFileSync("uv", ["run", "python", "-m", "pipeline", "carry", file, "--body", id, "--out", out], {
    cwd: root,
    stdio: "inherit",
  });
  const data = JSON.parse(readFileSync(out, "utf8"));
  for (const [poses, joints, degrees] of TURNED[id] ?? []) {
    for (const [name, { angles }] of Object.entries(data.poses).filter(([name]) => poses.test(name))) {
      if (!angles) throw new Error(`${name} has no angles`);
      for (const joint of joints) {
        const given = (angles[joint] ??= {});
        for (const [rotation, by] of Object.entries(degrees)) {
          given[rotation] = Math.round(((given[rotation] ?? 0) + by) * 1000) / 1000;
        }
      }
    }
  }
  writeFileSync(out, JSON.stringify(data));
  return out;
}

// Whether a run failed by nothing but what `SHOWING` keeps.
function shows(id, report) {
  const failed = JSON.parse(readFileSync(report, "utf8")).filter(({ ok }) => ok === false);
  return failed.every(({ name, detail }) => {
    const over = [...detail.matchAll(/(\w+)(?: frame \d+)?: ([\d.]+)% of the rays \(limit/g)];
    const kept = ([, what, share]) =>
      SHOWING[id]?.some(([clip, most]) => what.replace(/_\d+$/, "") === clip && share <= most);
    return name === "see-through" && over.length > 0 && over.every(kept);
  });
}

try {
  for (const id of BODIES) {
    const folder = motionOf(id);
    const { name, dist } = filesOf(id);
    mkdirSync(folder, { recursive: true });
    for (const file of files) {
      const out = join(scratch, id, basename(file, ".json"));
      const own = id === BODIES[0] ? forBody(id, file) : carried(id, forBody(id, file));
      const args = ["run", "python", "-m", "pipeline", "motion", own, "--body", id, "--out", out];
      const { status } = spawnSync("uv", args, { cwd: root, stdio: "inherit" });
      if (status !== 0 && !(status && shows(id, join(out, "report.json")))) process.exit(status ?? 1);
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
