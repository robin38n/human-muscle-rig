import { svelte } from "@sveltejs/vite-plugin-svelte";
import { defineConfig } from "vite";

export default defineConfig({
  base: "./", // relative URLs, so the build works from any folder (GitHub Pages)
  plugins: [svelte()],
  server: { port: 8080 },
  build: {
    license: { fileName: "licenses.md" }, // notices of the bundled packages; minifying drops their comments
    chunkSizeWarningLimit: 1000, // three.js alone is above the 500 kB default
  },
});
