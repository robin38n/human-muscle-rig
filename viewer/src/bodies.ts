// The bodies the viewer offers, the male one and those beside it. Each has files of its own (tools/viewer-assets.mjs
// lists them in bodies.json), so showing another one loads the page anew; the view goes along.
import type { DebugState } from "./debug";
import type { Key } from "./i18n";
import { FILE, MAKING } from "./state/names";

export type BodyId = "male" | "female";
export interface Body {
  id: BodyId;
  /** Its metadata's file name, in the folder of the models. */
  metadata: string;
}

export const SEX_TEXT: Record<BodyId, Key> = { male: "sexMale", female: "sexFemale" };
const MALE: Body = { id: "male", metadata: "human-muscle-rig.json" };
const BODY_KEY = "hmr.body";
const VIEW_KEY = "hmr.view";

/** The bodies in the folder of the models; the male one alone where there is no list. */
export async function bodiesIn(base: string): Promise<Body[]> {
  const res = await fetch(`${base}bodies.json`);
  const { bodies } = (res.ok ? await res.json() : { bodies: [] }) as { bodies: Body[] };
  return bodies.length ? bodies : [MALE];
}

/** The body to start on: ?body=<id> in the page's URL, else the one chosen last time, else the first. */
export function startBody(bodies: Body[], search: string): Body {
  let saved: string | null = null;
  try {
    saved = localStorage.getItem(BODY_KEY);
  } catch {
    // storage blocked
  }
  const asked = new URLSearchParams(search).get("body");
  const named = (id: string | null) => bodies.find((b) => b.id === id);
  return named(asked) ?? named(saved) ?? bodies[0];
}

/**
 * Of a view what another body can show: not the points marked, which are on this one's skin, nor the file open or the
 * clip being made, which are written on it; a pose or a clip's frame of these goes along by its angles. Theme and scene
 * stay out, as the page starts on those chosen (look.ts), and so does the comparison of the sexes, this body's own.
 */
export function viewFor(view: DebugState): Partial<DebugState> {
  const { theme: _t, scene: _s, ...rest } = viewBeside(view);
  if (!written(rest.pose) && !written(rest.clip?.name)) return rest;
  return { ...rest, pose: null, clip: null, setup: null, hold: undefined, reach: undefined };
}

/**
 * Of a view what the other body in the comparison of the sexes is handed: as `viewFor`, with theme and scene, and a
 * pose or clip of the file open or the clip being made by its key, which the other body lacks (`Viewer.takeView`).
 */
export function viewBeside(view: DebugState): Partial<DebugState> {
  const { about: _a, marks: _m, file: _f, making: _c, compareBodies: _b, ...rest } = view;
  if (written(rest.useFrom?.name)) rest.useFrom = null;
  return rest;
}

// A key of the file open or of the clip being made.
const written = (key?: string | null) => !!key && (key.startsWith(FILE) || key.startsWith(MAKING));

/** Load the page anew on another body, remembered, with the view handed over; `go` opens a URL. */
export function changeBody(id: BodyId, view: DebugState, go = (url: string) => location.replace(url)) {
  const url = new URL(location.href);
  url.searchParams.delete("glb");
  url.searchParams.delete("body");
  try {
    localStorage.setItem(BODY_KEY, id);
    sessionStorage.setItem(VIEW_KEY, JSON.stringify(viewFor(view)));
  } catch {
    url.searchParams.set("body", id); // storage blocked: the body by the URL, in the view the viewer starts with
  }
  go(url.href);
}

/** The view handed over by `changeBody`, once; null without one. */
export function viewHandedOver(): Partial<DebugState> | null {
  try {
    const text = sessionStorage.getItem(VIEW_KEY);
    sessionStorage.removeItem(VIEW_KEY);
    return text ? (JSON.parse(text) as Partial<DebugState>) : null;
  } catch {
    return null; // storage blocked or unreadable
  }
}
