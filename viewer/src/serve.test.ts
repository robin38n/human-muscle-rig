import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, sep } from "node:path";
import { expect, it, onTestFinished } from "vitest";

const { startServer } = await import(new URL("../../tools/serve.mjs", import.meta.url).href);

async function serving(root: (dir: string) => string) {
  const dir = mkdtempSync(join(tmpdir(), "serve-"));
  mkdirSync(join(dir, "shown/fonts"), { recursive: true });
  writeFileSync(join(dir, "shown/a.json"), "{}");
  writeFileSync(join(dir, "shown/fonts/one.woff2"), "");
  writeFileSync(join(dir, "secret.json"), "{}");
  symlinkSync(dir, join(dir, "shown/out"), "junction");
  const { server, port } = await startServer(0, root(dir));
  onTestFinished(() => {
    server.close();
    rmSync(dir, { recursive: true });
  });
  const ask = (path: string) => fetch(`http://localhost:${port}/${path}`);
  return { server, ask };
}

it("serves its folder to this machine alone", async () => {
  const { server, ask } = await serving((dir) => join(dir, "shown"));
  expect(["127.0.0.1", "::1"]).toContain(server.address().address);
  expect((await ask("a.json")).status).toBe(200);
  expect((await ask("fonts/one.woff2")).headers.get("content-type")).toBe("font/woff2");
});

it("serves nothing that lies outside its folder, by a path or through a link", async () => {
  const { ask } = await serving((dir) => join(dir, "shown"));
  for (const path of ["b.json", "..%2Fsecret.json", "..%5Csecret.json", "out/secret.json", "a.json/b", "fonts"])
    expect([path, (await ask(path)).status]).toEqual([path, 404]);
});

it.each([
  ["with a slash at its end", (dir: string) => `${dir}${sep}shown${sep}`],
  ["on a way round", (dir: string) => `${dir}/shown/fonts/..`],
])("serves a folder named %s", async (_, root) => {
  const { ask } = await serving(root);
  expect((await ask("a.json")).status).toBe(200);
});

it("says at once that its folder is missing", async () => {
  await expect(startServer(0, join(tmpdir(), "no-such-folder"))).rejects.toThrow("no such file or directory");
});
