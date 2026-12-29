import { fetchFile } from "./ahead";
import { save, saved } from "./storage";

export type BodyId = "male" | "female";
export interface Body {
  id: BodyId;
  metadata: string;
}

const MALE: Body = { id: "male", metadata: "human-muscle-rig.json" };
const BODY_KEY = "hmr.body";

export async function bodiesIn(base: string): Promise<Body[]> {
  const res = await fetchFile(`${base}bodies.json`);
  const { bodies } = (res.ok ? await res.json() : { bodies: [] }) as { bodies: Body[] };
  return bodies.length ? bodies : [MALE];
}

export function startBody(bodies: Body[], search: string): Body {
  const ids = bodies.map((b) => b.id);
  const id = ids.find((i) => i === new URLSearchParams(search).get("body")) ?? saved(BODY_KEY, ids, ids[0]);
  return bodies[ids.indexOf(id)];
}

export function rememberBody(id: BodyId) {
  save(BODY_KEY, id);
  const url = new URL(location.href);
  url.searchParams.delete("body");
  url.searchParams.delete("glb");
  if (url.href !== location.href) history.replaceState(history.state, "", url);
}
