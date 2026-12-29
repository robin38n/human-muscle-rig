import { spawnSync } from "node:child_process";
import { chmodSync, cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, it, onTestFinished } from "vitest";

const tools = fileURLToPath(new URL("../../tools", import.meta.url));
const uv = `#!/bin/sh
set -eu
shift 4
if [ "$1" = carry ]; then
  mkdir -p "$(dirname "$6")"
  cp "$2" "$6"
  exit
fi
mkdir -p "$6"
if [ "$FAIL" = "$4" ]; then exit 1; fi
if [ "$FAIL" = killed ]; then kill -9 $$; fi
cp "$2" "$6/motion.json"
name=human-muscle-rig
if [ "$4" = female ]; then name=human-muscle-rig.female; fi
printf new > "$6/$name.clip.turn.json.deflate"
`;

it.skipIf(process.platform === "win32").each(["killed", "female", "none"])(
  "updates both motion libraries only after every bake completes (failure: %s)",
  (failure) => {
    const root = mkdtempSync(join(tmpdir(), "bake-"));
    onTestFinished(() => rmSync(root, { recursive: true, force: true }));
    const put = (path: string, text: string) => {
      mkdirSync(dirname(join(root, path)), { recursive: true });
      writeFileSync(join(root, path), text);
    };
    for (const name of ["bake-motion", "body", "library"])
      cpSync(join(tools, `${name}.mjs`), join(root, "tools", `${name}.mjs`));
    const data = JSON.stringify({ poses: {}, clips: { turn: {} }, setups: {} });
    put("motion/a.json", data);
    put("motion/female/a.json", "old");
    for (const folder of ["motion", "motion/female"]) {
      put(join(folder, "a/turn.json.deflate"), "old");
      put(join(folder, "skeleton.sha256"), "old");
    }
    const meta = JSON.stringify({ compatibility: { skeletonSha256: "next" } });
    put("unreleased/dist/human-muscle-rig.json", meta);
    put("unreleased/dist-female/human-muscle-rig.female.json", meta);
    put("bin/uv", uv);
    chmodSync(join(root, "bin/uv"), 0o755);
    const env = { ...process.env, PATH: join(root, "bin") + delimiter + process.env.PATH, TMPDIR: root, FAIL: failure };
    const { status } = spawnSync(process.execPath, ["tools/bake-motion.mjs"], { cwd: root, env });
    const done = failure === "none";
    expect(status).toBe(done ? 0 : 1);
    for (const folder of ["motion", "motion/female"]) {
      const read = (file: string) => readFileSync(join(root, folder, file), "utf8");
      expect(read("a/turn.json.deflate")).toBe(done ? "new" : "old");
      expect(read("skeleton.sha256")).toBe(done ? "next\n" : "old");
    }
    expect(readFileSync(join(root, "motion/female/a.json"), "utf8")).toBe(done ? data : "old");
  },
);
