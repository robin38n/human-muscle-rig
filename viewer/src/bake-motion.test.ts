import { spawnSync } from "node:child_process";
import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it, onTestFinished } from "vitest";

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
const data = JSON.stringify({ poses: {}, clips: { turn: {} }, setups: {} });
const FOLDERS = ["motion", "motion/female"];

function library(files: Record<string, string>) {
  const root = mkdtempSync(join(tmpdir(), "bake-"));
  onTestFinished(() => rmSync(root, { recursive: true, force: true }));
  const put = (path: string, text: string) => {
    mkdirSync(dirname(join(root, path)), { recursive: true });
    writeFileSync(join(root, path), text);
  };
  for (const name of ["bake-motion", "body", "library"])
    cpSync(join(tools, `${name}.mjs`), join(root, "tools", `${name}.mjs`));
  for (const folder of FOLDERS) {
    put(join(folder, "a/turn.json.deflate"), "old");
    put(join(folder, "skeleton.sha256"), "old");
  }
  const meta = JSON.stringify({ compatibility: { skeletonSha256: "next" } });
  put("unreleased/dist/human-muscle-rig.json", meta);
  put("unreleased/dist-female/human-muscle-rig.female.json", meta);
  put("bin/uv", uv);
  chmodSync(join(root, "bin/uv"), 0o755);
  for (const [path, text] of Object.entries(files)) put(path, text);
  const env = { ...process.env, PATH: join(root, "bin") + delimiter + process.env.PATH, TMPDIR: root };
  return {
    bake: (FAIL = "none") =>
      spawnSync(process.execPath, ["tools/bake-motion.mjs"], { cwd: root, env: { ...env, FAIL }, encoding: "utf8" }),
    has: (path: string) => existsSync(join(root, path)),
    read: (path: string) => readFileSync(join(root, path), "utf8"),
  };
}

describe.skipIf(process.platform === "win32")("the motion libraries", () => {
  it.each(["killed", "female", "none"])("are updated only after every bake completes (failure: %s)", (failure) => {
    const { bake, read } = library({ "motion/a.json": data, "motion/female/a.json": "old" });
    const done = failure === "none";
    expect(bake(failure).status).toBe(done ? 0 : 1);
    for (const folder of FOLDERS) {
      expect(read(`${folder}/a/turn.json.deflate`)).toBe(done ? "new" : "old");
      expect(read(`${folder}/skeleton.sha256`)).toBe(done ? "next\n" : "old");
    }
    expect(read("motion/female/a.json")).toBe(done ? data : "old");
  });

  it("have nothing left of the last move that is taken out", () => {
    const { bake, has, read } = library({ "motion/female/a.json": data });
    expect(bake().status).toBe(0);
    for (const folder of FOLDERS) {
      expect(has(`${folder}/a`)).toBe(false);
      expect(read(`${folder}/skeleton.sha256`)).toBe("next\n");
    }
    expect(has("motion/female/a.json")).toBe(false);
  });

  it.each(["released", "female"])("lose nothing to a move called %s, as the folder of that name has others", (name) => {
    const kept = `motion/${name}/b/turn.json.deflate`;
    const { bake, read } = library({ "motion/a.json": data, [`motion/${name}.json`]: data, [kept]: "kept" });
    const { status, stderr } = bake();
    expect(status).toBe(1);
    expect(stderr).toContain("holds more than baked frames");
    expect(read(kept)).toBe("kept");
    expect(read("motion/a/turn.json.deflate")).toBe("old");
  });
});
