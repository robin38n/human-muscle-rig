import { mount } from "svelte";
import { createApi } from "./api";
import App from "./App.svelte";
import { Viewer } from "./state.svelte";
import Hint from "./ui/Hint.svelte";
import "./app.css";

const MODEL = "./model/"; // filled by tools/viewer-assets.mjs
const canvas = document.querySelector<HTMLCanvasElement>("#view")!;
const target = document.querySelector<HTMLElement>("#app")!;

async function init() {
  const viewer = await Viewer.load(canvas, MODEL);
  viewer.start();
  mount(App, { target, props: { viewer } });
  Object.assign(window.hmr, createApi(viewer));
}

window.hmr = { ready: init() };
window.hmr.ready.catch((error: Error) => {
  console.error(error);
  mount(Hint, { target, props: { error } });
});
