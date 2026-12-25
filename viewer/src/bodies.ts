// The bodies the viewer offers, the male one and those beside it. Each has files of its own (tools/viewer-assets.mjs
// lists them in bodies.json), which are loaded when it is first asked for (state.svelte.ts).
import { fetchFile } from "./ahead";
import { save, saved } from "./storage";

export type BodyId = "male" | "female";
export interface Body {
  id: BodyId;
  /** Its metadata's file name, in the folder of the models. */
  metadata: string;
}

const MALE: Body = { id: "male", metadata: "human-muscle-rig.json" };
const BODY_KEY = "hmr.body";

/** The bodies in the folder of the models; the male one alone where there is no list. */
export async function bodiesIn(base: string): Promise<Body[]> {
  const res = await fetchFile(`${base}bodies.json`);
  const { bodies } = (res.ok ? await res.json() : { bodies: [] }) as { bodies: Body[] };
  return bodies.length ? bodies : [MALE];
}

/** The body to start on: ?body=<id> in the page's URL, else the one chosen last time, else the first. */
export function startBody(bodies: Body[], search: string): Body {
  const ids = bodies.map((b) => b.id);
  const id = ids.find((i) => i === new URLSearchParams(search).get("body")) ?? saved(BODY_KEY, ids, ids[0]);
  return bodies[ids.indexOf(id)];
}

/** Start on this body next time: it is kept, and the page's URL no longer names the one or the file it started on. */
export function rememberBody(id: BodyId) {
  save(BODY_KEY, id);
  const url = new URL(location.href);
  url.searchParams.delete("body");
  url.searchParams.delete("glb");
  if (url.href !== location.href) history.replaceState(history.state, "", url);
}
