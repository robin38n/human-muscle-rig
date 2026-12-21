// Puts the viewer online (docs/adr/viewer-hosting.md): the viewer built from this commit with the model of the last
// release, started once as a desktop and once as a phone, becomes the one commit of the branch gh-pages, which GitHub
// Pages serves.
// Usage: pnpm viewer:publish [--dry]   (--dry: build and check it, push nothing)
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { pathToFileURL } from "node:url";
import { filesOf } from "./body.mjs";
import { openViewer, root } from "./viewer-session.mjs";

const ONLINE = "https://robin38n.github.io/human-muscle-rig/";
const site = join(root, "viewer", "dist");
const SCREENS = [{ viewport: { width: 1280, height: 800 } }, { viewport: { width: 390, height: 664 }, touch: true }];

/** The motion files a built viewer took from a library: they are not part of the project, so none goes online. */
export function libraryIn(site) {
  const shelf = join(site, "library");
  if (!existsSync(shelf)) return [];
  return readdirSync(shelf, { recursive: true }).filter((f) => f.endsWith(".json") && basename(f) !== "index.json");
}

function git(args, { env, ...options } = {}) {
  return execFileSync("git", args, { cwd: root, encoding: "utf8", env: { ...process.env, ...env }, ...options }).trim();
}

function stop(why) {
  console.error(why);
  process.exit(1);
}

// What is online is the viewer of a commit anyone can read.
function publicCommit() {
  if (git(["status", "--porcelain"])) stop("not published: the working tree has changes; commit them first");
  git(["fetch", "--quiet", "origin", "main"]);
  const commit = git(["rev-parse", "--short", "HEAD"]);
  try {
    git(["merge-base", "--is-ancestor", "HEAD", "origin/main"]);
  } catch {
    stop(`not published: ${commit} is not on main at GitHub; push it first`);
  }
  return commit;
}

async function check() {
  const taken = libraryIn(site);
  if (taken.length) stop(`not published: it took a library along (VIEWER_LIBRARY): ${taken.join(", ")}`);
  process.env.VIEWER_BUILT = "1"; // by pnpm viewer:build, not as the pipeline has it
  for (const screen of SCREENS) {
    const { errors, close } = await openViewer(screen);
    await close();
    if (errors.length) stop(`not published: it does not start:\n${errors.join("\n")}`);
  }
}

function push(commit) {
  const { name } = filesOf("male");
  const { version } = JSON.parse(readFileSync(join(site, "model", `${name}.json`), "utf8"));
  writeFileSync(join(site, ".nojekyll"), ""); // GitHub Pages serves the files as they are
  const scratch = mkdtempSync(join(tmpdir(), "viewer-publish-"));
  try {
    const own = { cwd: site, env: { GIT_INDEX_FILE: join(scratch, "index") } };
    const where = [`--git-dir=${git(["rev-parse", "--absolute-git-dir"])}`, `--work-tree=${site}`];
    git([...where, "add", "--all", "."], own);
    const tree = git([...where, "write-tree"], own);
    const made = git(["commit-tree", tree, "-m", `chore: the viewer of ${commit} with the model ${version}`]);
    git(["push", "--force", "origin", `${made}:refs/heads/gh-pages`], { stdio: ["ignore", "pipe", "inherit"] });
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
  console.log(`published: the viewer of ${commit} with the model ${version}, in about a minute at ${ONLINE}`);
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const dry = process.argv.includes("--dry");
  const commit = dry ? null : publicCommit();
  // pnpm viewer:build has built it by now (package.json)
  await check();
  if (dry) console.log("checked, not published");
  else push(commit);
}
