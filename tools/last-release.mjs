import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { extract, unpack } from "./archives.mjs";
import { filesOf, root } from "./body.mjs";

const scratch = mkdtempSync(join(tmpdir(), "last-release-"));
try {
  const asked = ["release", "download", "--pattern", "human-muscle-rig*.zip", "--dir", scratch];
  execFileSync("gh", asked, { cwd: root, stdio: "inherit" });
  const folders = readdirSync(scratch).map((zip) => extract(join(scratch, zip), join(scratch, zip.slice(0, -4))));
  for (const { id, release, version, count } of unpack(folders, root))
    console.log(`${release}/: ${filesOf(id).name} ${version}, ${count} files`);
} finally {
  rmSync(scratch, { recursive: true, force: true });
}
