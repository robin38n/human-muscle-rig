// Fetches the last release from GitHub into dist/ and dist-<body>/, every file held to the release's checksums: what
// `pnpm viewer:build` shows and so what is online (docs/adr/viewer-hosting.md).
// Usage: node tools/last-release.mjs   (needs unzip, and gh signed in; it replaces no folder that is there already)
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { BODIES, filesOf } from "./body.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const run = (command, ...args) => execFileSync(command, args, { cwd: root, stdio: "inherit" });

const scratch = mkdtempSync(join(tmpdir(), "last-release-"));
try {
  run("gh", "release", "download", "--pattern", "human-muscle-rig*.zip", "--dir", scratch); // not the source meshes beside them
  const files = join(scratch, "files");
  for (const zip of readdirSync(scratch)) run("unzip", "-q", "-j", join(scratch, zip), "-d", files);
  for (const id of BODIES) {
    const { name, release } = filesOf(id);
    const sums = `${name}.SHA256SUMS`;
    if (!existsSync(join(files, sums))) {
      if (id === BODIES[0]) throw new Error(`the last release has no ${sums}`);
      continue; // released without this body
    }
    const folder = join(root, release);
    if (existsSync(folder)) throw new Error(`${release}/ is there already: move it away to fetch it anew`);
    const listed = readFileSync(join(files, sums), "utf8").trim().split("\n");
    for (const line of listed) {
      const [sum, file] = line.split(/\s+/);
      const found = createHash("sha256")
        .update(readFileSync(join(files, file)))
        .digest("hex");
      if (found !== sum) throw new Error(`${file} is not the one the release lists`);
    }
    mkdirSync(folder);
    for (const file of [sums, ...listed.map((line) => line.split(/\s+/)[1])]) {
      copyFileSync(join(files, file), join(folder, file));
    }
    const { version } = JSON.parse(readFileSync(join(folder, `${name}.json`), "utf8"));
    console.log(`${release}/: ${name} ${version}, ${listed.length} files`);
  }
} finally {
  rmSync(scratch, { recursive: true, force: true });
}
