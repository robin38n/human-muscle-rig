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

// three's meshopt decoder is meshoptimizer's, with a copyright of its own that `build.license` files under three:
// its two header lines and the MIT terms they name go beside the bundle too.
const MIT = `Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
`;
const decoderLicence = (): Plugin => ({
  name: "decoder-licence",
  apply: "build",
  generateBundle() {
    const file = fileURLToPath(import.meta.resolve("three/addons/libs/meshopt_decoder.module.js"));
    const head = readFileSync(file, "utf8").split("\n", 2);
    if (!head.every((line) => line.startsWith("//"))) this.error("the meshopt decoder no longer opens with its notice");
    const source = [...head.map((line) => line.replace(/^\/\/\s?/, "")), "", MIT].join("\n");
    this.emitFile({ type: "asset", fileName: "assets/meshoptimizer-LICENSE.txt", source });
  },
});

// The picture a link to the page shows, beside the page (index.html names it).
const socialPreview = (): Plugin => ({
  name: "social-preview",
  apply: "build",
  generateBundle() {
    const source = readFileSync(new URL("../docs/img/social-preview.jpg", import.meta.url));
    this.emitFile({ type: "asset", fileName: "social-preview.jpg", source });
  },
});

export default defineConfig({
  base: "./", // relative URLs, so the build works from any folder (GitHub Pages)
  plugins: [svelte(), fontLicence(), decoderLicence(), socialPreview()],
  server: { port: 8080 },
  build: {
    license: { fileName: "licenses.md" }, // notices of the bundled packages; minifying drops their comments
    chunkSizeWarningLimit: 1000, // three.js alone is above the 500 kB default
  },
});
