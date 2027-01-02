import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { extract, unpack } from "./archives.mjs";
import { filesOf, root } from "./body.mjs";

const scratch = mkdtempSync(join(tmpdir(), "last-release-"));
try {
  const asked = ["release", "download", "--pattern", "human-muscle-rig*.zip", "--dir", scratch];
  execFileSync("gh", asked, { cwd: root, stdio: "inherit" });
  const folders = readdirSync(scratch).map((zip) => extract(join(scratch, zip), join(scratch, zip.slice(0, -4))));
  for (const { id, release, count } of unpack(folders, root)) {
    const { name } = filesOf(id);
    const { version } = JSON.parse(readFileSync(join(root, release, `${name}.json`), "utf8"));
    console.log(`${release}/: ${name} ${version}, ${count} files`);
  }
} finally {
  rmSync(scratch, { recursive: true, force: true });
}
