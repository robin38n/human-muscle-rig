// The debug state: everything needed to rebuild what the viewer shows, as text to paste into a chat.
import type { Theme } from "./engine/backdrop";
import type { Mode, Vec3, ViewSpec } from "./engine/meta";
import type { Angles } from "./engine/rig";
import type { Role } from "./engine/roles";
import type { CameraState } from "./engine/view";
import type { SceneOptions } from "./look";

export interface Mark {
  structure: string;
  layer: string;
  point: Vec3; // where the surface was when marked
  vertex: number; // nearest vertex of the loaded GLB
  rest: Vec3; // that vertex in the rest pose
}

export interface DebugState {
  about: string;
  model: { name: string; version: string; file: string };
  viewport: [number, number]; // canvas size in CSS pixels
  camera: CameraState;
  view: ViewSpec; // the same view as a verification shot (rig/shots.yaml, hmr.setView)
  mode: Mode;
  opacity: number;
  theme?: Theme; // as shown, with "system" resolved
  scene?: SceneOptions; // states copied before theme and scene were recorded lack both
  layers: Record<string, boolean>;
  highlight: string[]; // structure ids
  stretched?: boolean; // the stretched structures shown; states copied before it was recorded lack it
  roles?: Partial<Record<Role, string[]>>; // structure ids by role, as set through hmr.setRoles
  pose: string | null; // a pose of the metadata …
  clip: { name: string; time: number } | null; // … or a clip at a time
  setup?: string | null; // the equipment on stage; states copied before it was recorded lack it
  angles: Angles; // named angles of what is shown, as in rig/motion.yaml; zero angles left out
  rootTranslation: Vec3;
  marks: Mark[];
}

export const ABOUT = "human-muscle-rig viewer state: hmr.setState(state) or tools/viewer-state.mjs rebuilds this view";

/** Angles rounded to 0.01° without the zero ones. */
export function tidyAngles(angles: Angles): Angles {
  const out: Angles = {};
  for (const [joint, a] of Object.entries(angles)) {
    const kept = Object.entries(a)
      .map(([dof, v]) => [dof, Math.round(v * 100) / 100] as const)
      .filter(([, v]) => v !== 0);
    if (kept.length) out[joint] = Object.fromEntries(kept);
  }
  return out;
}

/** JSON with numbers to 5 decimals and short arrays and angle sets on one line each. */
export function formatState(state: DebugState): string {
  const json = JSON.stringify(state, (_, v) => (typeof v === "number" ? Math.round(v * 1e5) / 1e5 : v), 2);
  return json
    .replace(/\[\s*([^[\]{}]*?)\s*\]/g, (_, inner: string) => `[${inner.replace(/\s+/g, " ")}]`)
    .replace(/\{\s*("[\w]+": -?[\d.e+-]+,?\s*)+\}/g, (m) =>
      m.replace(/\s+/g, " ").replace("{ ", "{").replace(" }", "}"),
    );
}

export interface Summary {
  hiddenLayers: string[];
  shows: "clip" | "pose" | "own"; // own: the angles are the pose
  camera: { azimuth: number; elevation: number; distance: number };
  angles: { joint: string; values: string }[];
}

/** What the Debug tab lists above the text, taken from the state alone so the two cannot differ. */
export function summarize(state: DebugState): Summary {
  const { position, target } = state.camera;
  return {
    hiddenLayers: Object.keys(state.layers).filter((id) => !state.layers[id]),
    shows: state.clip ? "clip" : state.pose ? "pose" : "own",
    camera: {
      azimuth: state.view.azimuth,
      elevation: state.view.elevation,
      distance: Math.hypot(...position.map((v, i) => v - target[i])),
    },
    angles: Object.entries(state.angles).map(([joint, a]) => ({
      joint,
      values: Object.entries(a)
        .map(([dof, v]) => `${dof} ${v}°`)
        .join(", "),
    })),
  };
}

/** A pose for rig/motion.yaml: `name:` and one line per joint. */
export function poseSpec(name: string, angles: Angles): string {
  const lines = Object.entries(tidyAngles(angles)).map(
    ([joint, a]) =>
      `    ${joint}: {${Object.entries(a)
        .map(([dof, v]) => `${dof}: ${v}`)
        .join(", ")}}`,
  );
  return [`  ${name}:`, ...lines].join("\n") + "\n";
}
