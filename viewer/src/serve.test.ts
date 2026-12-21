import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";

// The server of the viewer's tools (tools/serve.mjs), whose folder may hold a private library.
const { startServer } = await import(new URL("../../tools/serve.mjs", import.meta.url).href);

it("serves its folder to this machine alone", async () => {
  const dir = mkdtempSync(join(tmpdir(), "serve-"));
  writeFileSync(join(dir, "a.json"), "{}");
  const { server, port } = await startServer(0, dir);
  try {
    expect(["127.0.0.1", "::1"]).toContain(server.address().address);
    expect((await fetch(`http://localhost:${port}/a.json`)).status).toBe(200);
  } finally {
    server.close();
    rmSync(dir, { recursive: true });
  }
});
