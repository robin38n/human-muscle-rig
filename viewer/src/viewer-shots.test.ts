import { spawnSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it, onTestFinished } from "vitest";

const tools = fileURLToPath(new URL("../../tools", import.meta.url));
const session = `
export { root } from "./body.mjs";
export const bundleKey = () => "viewer";
export const CHROMIUM_ARGS = [process.env.DRAWN_BY];
export const picture = async () => JSON.stringify(process.env.VIEWER_LIBRARY);
const page = { evaluate: async () => {}, close: async () => {} };
export const openBrowser = async () => ({ errors: [], newPage: async () => page, close: async () => {} });
`;

function repository(shot: object) {
  const root = mkdtempSync(join(tmpdir(), "shots-"));
  onTestFinished(() => rmSync(root, { recursive: true, force: true }));
  const put = (path: string, text: string) => {
    mkdirSync(dirname(join(root, path)), { recursive: true });
    writeFileSync(join(root, path), text);
  };
  for (const name of ["body", "library", "serve", "viewer-assets", "viewer-shots"])
    cpSync(join(tools, `${name}.mjs`), join(root, "tools", `${name}.mjs`));
  put("tools/viewer-session.mjs", session);
  const files = { glb: "a.glb", glbMeshopt: "a.meshopt.glb", notice: "a.md" };
  const face = { files: { glbMeshopt: "a.face.glb" } };
  for (const file of [...Object.values(files), face.files.glbMeshopt]) put(`unreleased/dist/${file}`, "");
  const meta = { files, face, poses: { stand: {} }, clips: [{ name: "turn" }], setups: {} };
  put("unreleased/dist/human-muscle-rig.json", JSON.stringify(meta));
  put("build/verify/shots.json", JSON.stringify({ size: [8, 8], shots: [{ name: "one", mode: "normal", ...shot }] }));
  const env = { ...process.env, PIPELINE_BODY: "male", PIPELINE_FRESH: "", VIEWER_LIBRARY: join(root, "moves") };
  const run = (drawnBy = "processor") =>
    spawnSync(process.execPath, ["tools/viewer-shots.mjs"], {
      cwd: root,
      env: { ...env, DRAWN_BY: drawnBy },
      encoding: "utf8",
    });
  return { root, put, run };
}

describe("the verification shots", () => {
  it("are drawn without a library and stay as they are when one changes, which the viewer beside them keeps", () => {
    const { root, put, run } = repository({ pose: "stand" });
    put("moves/a.json", JSON.stringify({ poses: {} }));
    expect(run().stdout).toContain("1 shots (1 rendered, 0 unchanged)");
    expect(readFileSync(join(root, "build/renders/web/one.png"), "utf8")).toBe('""');
    expect(existsSync(join(root, "viewer/public/library/a.json"))).toBe(true);
    put("moves/a.json", JSON.stringify({ poses: { stand: {} } }));
    expect(run().stdout).toContain("1 shots (0 rendered, 1 unchanged)");
  });

  it("are drawn again when the face changes or something else draws them", () => {
    const { put, run } = repository({ pose: "stand" });
    run();
    put("unreleased/dist/a.face.glb", "another");
    for (const drawnBy of ["processor", "card"]) {
      expect(run(drawnBy).stdout).toContain("1 shots (1 rendered, 0 unchanged)");
      expect(run(drawnBy).stdout).toContain("1 shots (0 rendered, 1 unchanged)");
    }
  });

  it.each([{ pose: "leap" }, { clip: "leap" }])("name an example, or the run fails and says which: %o", (shot) => {
    const { status, stderr } = repository(shot).run();
    expect(status).toBe(1);
    expect(stderr).toContain(`shot one: unreleased/dist/human-muscle-rig.json has no ${Object.keys(shot)[0]} leap`);
  });
});
