import { spawnSync } from "node:child_process";
import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, it, onTestFinished } from "vitest";

// tools/bake-motion.mjs in a repository of its own, with a uv that makes its --out folder and is then killed.
const tools = fileURLToPath(new URL("../../tools", import.meta.url));
const uv = `#!/bin/sh
while [ "$1" != --out ]; do shift; done
mkdir -p "$2"
kill -9 $$
`;

it.skipIf(process.platform === "win32")(
  "a run of pipeline motion that is killed fails the bake and leaves the baked frames",
  () => {
    const root = mkdtempSync(join(tmpdir(), "bake-"));
    onTestFinished(() => rmSync(root, { recursive: true, force: true }));
    const put = (path: string, text: string) => {
      mkdirSync(dirname(join(root, path)), { recursive: true });
      writeFileSync(join(root, path), text);
    };
    for (const name of ["bake-motion", "body", "library"])
      cpSync(join(tools, `${name}.mjs`), join(root, "tools", `${name}.mjs`));
    put("motion/a.json", JSON.stringify({ poses: {}, clips: {}, setups: {} }));
    put("motion/a/turn.json.deflate", "old");
    put("bin/uv", uv);
    chmodSync(join(root, "bin/uv"), 0o755);
    const env = { ...process.env, PATH: join(root, "bin") + delimiter + process.env.PATH, TMPDIR: root };
    const { status } = spawnSync(process.execPath, ["tools/bake-motion.mjs"], { cwd: root, env });
    expect(status).toBe(1);
    expect(existsSync(join(root, "motion/a/turn.json.deflate"))).toBe(true);
  },
);
