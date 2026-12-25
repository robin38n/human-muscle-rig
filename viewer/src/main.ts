import { mount } from "svelte";
import { createApi } from "./api";
import App from "./App.svelte";
import Stage from "./Stage.svelte";
import { Viewer } from "./state.svelte";
import Hint from "./ui/Hint.svelte";
import { watchPhone } from "./ui/phone.svelte";
import { fill } from "./ui/progress";
import Skip from "./ui/Skip.svelte";
import "./app.css";

const MODEL = "./model/"; // filled by tools/viewer-assets.mjs
const canvas = document.querySelector<HTMLCanvasElement>("#view")!;
const target = document.querySelector<HTMLElement>("#app")!; // the panel
const stage = canvas.parentElement!; // <main>: the figure and what is drawn over it

// The interface appears in its own typeface at once: fetch it while the model loads, but never wait long.
const FACES = ["400", "500", "600", "italic 400"].map((face) => `${face} 13px "IBM Plex Sans"`);
const fonts = Promise.race([
  Promise.allSettled(FACES.map((face) => document.fonts.load(face))),
  new Promise((done) => setTimeout(done, 3000)),
]);

const loaded = () => document.querySelector("#boot")?.remove();
const waits = document.querySelector<HTMLElement>("#boot .load-track")!; // the bar of index.html
watchPhone();

async function init() {
  const [viewer] = await Promise.all([Viewer.load(canvas, MODEL, (share) => fill(waits, share)), fonts]);
  viewer.start();
  loaded();
  mount(Skip, { target: document.querySelector<HTMLElement>("#skip")!, props: { viewer } });
  mount(Stage, { target: stage, props: { viewer } });
  mount(App, { target, props: { viewer } });
  Object.assign(window.hmr, createApi(viewer));
  await viewer.figure.complete(); // the tools ask for any of it
  for (const [part, { problem }] of Object.entries(viewer.figure.missing)) console.error(`${part}: ${problem}`);
}

window.hmr = { ready: init() };
window.hmr.ready.catch((error: Error) => {
  console.error(error);
  if (import.meta.env.DEV) {
    loaded();
    mount(Hint, { target, props: { error } });
  } else document.querySelector("#boot")?.classList.add("failed");
});
