import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import { defineConfig, type Plugin } from "vite";

// The typeface is bundled as files, which `build.license` does not list: its licence goes beside them.
const fontLicence = (): Plugin => ({
  name: "font-licence",
  apply: "build",
  generateBundle() {
    const source = readFileSync(fileURLToPath(import.meta.resolve("@fontsource/ibm-plex-sans/LICENSE")));
    this.emitFile({ type: "asset", fileName: "assets/IBM-Plex-Sans-LICENSE.txt", source });
  },
});

export default defineConfig({
  base: "./", // relative URLs, so the build works from any folder (GitHub Pages)
  plugins: [svelte(), fontLicence()],
  server: { port: 8080 },
  build: {
    license: { fileName: "licenses.md" }, // notices of the bundled packages; minifying drops their comments
    chunkSizeWarningLimit: 1000, // three.js alone is above the 500 kB default
  },
});
