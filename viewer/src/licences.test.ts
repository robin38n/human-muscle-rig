import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import type { Plugin } from "vite";
import { expect, it } from "vitest";
import config from "../vite.config";

const FREE = ["0BSD", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC0-1.0", "ISC", "MIT", "OFL-1.1", "Unlicense"];

it("ships only packages under licences that every app can follow", () => {
  const cwd = fileURLToPath(new URL("..", import.meta.url));
  const shell = process.platform === "win32";
  const listed = execFileSync("pnpm", ["licenses", "list", "--prod", "--json"], { cwd, shell, encoding: "utf8" });
  const licences = Object.keys(JSON.parse(listed));
  expect(licences).toContain("MIT");
  expect(licences.filter((licence) => !FREE.includes(licence))).toEqual([]);
});

it("puts beside the bundle the licences that vite does not list", () => {
  const files: Record<string, string> = {};
  const emitFile = ({ fileName, source }: { fileName: string; source: unknown }) => (files[fileName] = String(source));
  const fail = (message: string) => expect.fail(message);
  for (const { name, generateBundle } of config.plugins as Plugin[])
    if (name?.endsWith("-licence")) (generateBundle as () => void).call({ emitFile, error: fail });
  expect(files["assets/IBM-Plex-Sans-LICENSE.txt"]).toMatch(/Copyright[^]*SIL OPEN FONT LICENSE/i);
  expect(files["assets/meshoptimizer-LICENSE.txt"]).toMatch(/Copyright[^]*Permission is hereby granted/);
  expect(config.build?.license).toEqual({ fileName: "licenses.md" });
});
