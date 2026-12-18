// The debug state: everything needed to rebuild what the viewer shows, as text to paste into a chat.
import type { Theme } from "./engine/backdrop";
import type { SavedHold } from "./engine/holds";
import type { ClipSpec, Mode, MotionFile, PoseSpec, Variant, Vec3, ViewSpec } from "./engine/meta";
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

/** A pose or clip, by its key. */
export interface UseSource {
  kind: "pose" | "clip";
  name: string;
}

/**
 * Poses and clips go by keys that say where they come from: an example by its name, the open file's as
 * `file/<name>`, a library file's as `library/<file>/<name>`, the clip being made as `making/<name>`. A state
 * writes an example as `examples/<name>` where its name alone would mean the file's or the clip being made's, and
 * reads a name alone as it did before keys: the clip being made's, the open file's, the example's, else the first
 * library file's.
 */
export const nameOf = (key: string) => key.slice(key.lastIndexOf("/") + 1);

export interface DebugState {
  about: string;
  model: { name: string; version: string; file: string };
  variant?: Variant; // the model drawn (the full one in the comparison); states copied before it was recorded are the full model
  compare?: boolean; // both models side by side; states copied before it was recorded show one model
  compareBodies?: boolean; // the other body beside this one (Sex: Compare); left out when off
  viewport: [number, number]; // canvas size in CSS pixels
  camera: CameraState;
  view: ViewSpec; // the same view as a verification shot (rig/shots.yaml, hmr.setView)
  mode: Mode;
  opacity: number;
  theme?: Theme; // as shown, with "system" resolved
  scene?: SceneOptions; // states copied before theme and scene were recorded lack both, before the centre of mass lack that
  layers: Record<string, boolean>;
  highlight: string[]; // structure ids
  stretched?: boolean; // the stretched structures shown; states copied before it was recorded lack it
  use?: boolean; // the muscles in use shown (In use); states copied before it was recorded lack it
  useFrom?: UseSource | null; // an own pose: the pose or clip it was taken over from, whose muscles in use it shows
  roles?: Partial<Record<Role, string[] | Record<string, number>>>; // structure ids (with intensity) by role, hmr.setRoles
  pose: string | null; // a pose by its key (nameOf) …
  clip: { name: string; time: number } | null; // … or a clip at a time
  setup?: string | null; // the equipment on stage; states copied before it was recorded lack it
  hold?: SavedHold; // what keeps an own pose in place, if it keeps something; pins are points at their places
  reach?: string[]; // the legs of an own pose that bend to their held feet, by thigh joint
  angles: Angles; // named angles of what is shown, as in rig/motion.yaml; zero angles left out
  rootTranslation: Vec3;
  marks: Mark[];
  file?: { name: string; motion: MotionFile }; // the motion file opened, whose poses and clips are shown too
  making?: Made | null; // the clip being made in the viewer
}

/** A clip being made: as a motion file writes it, the poses made for its keys, and the chosen key by index. */
export interface Made {
  name: string;
  clip: ClipSpec;
  poses: Record<string, PoseSpec>;
  key: number | null;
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

/** The props of a setup as the metadata lists them (the ones a hold is written with). */
export type SetupProps = { id: string; kind: string; at: Vec3; axis?: string }[];

const FACES = [
  ["right", "left"],
  ["bottom", "top"],
  ["back", "front"],
]; // by axis, then by the sign of the normal

/** A target in the form rig/motion/ writes it; null for a pin kept at its place, which a pose cannot say. */
function targetSpec(entry: SavedHold[string], props: SetupProps): string | null {
  if (entry.prop === "floor") return "floor";
  const prop = props.find((p) => p.id === entry.prop);
  if (!prop) return null;
  if (entry.kind === "line") return prop.id;
  if (prop.kind === "ring") {
    const r = (v: number) => Math.round(v * 1e4) / 1e4;
    const swing = [r(entry.point[0] - prop.at[0]), r(entry.point[2] - prop.at[2])];
    const options = [
      swing[0] || swing[1] ? `swing: [${swing.join(", ")}]` : "",
      entry.tilt ? `tilt: ${entry.tilt}` : "",
    ];
    return options.some(Boolean) ? `{prop: ${prop.id}, ${options.filter(Boolean).join(", ")}}` : prop.id;
  }
  if (entry.kind === "point") {
    const i = "xyz".indexOf(prop.axis ?? "x");
    const at = entry.point[i] - prop.at[i];
    return `{prop: ${prop.id}, at: ${Math.round(at * 1e4) / 1e4}}`;
  }
  const normal = entry.normal!;
  const axis = normal.map(Math.abs).indexOf(Math.max(...normal.map(Math.abs)));
  const face = FACES[axis][normal[axis] > 0 ? 1 : 0];
  return face === "top" ? prop.id : `{prop: ${prop.id}, face: ${face}}`;
}

/** A hold in the form rig/motion/ writes it: `{anchor: target}`, a pair of twins that agree as one anchor. */
export function holdSpec(hold: SavedHold, props: SetupProps): string | null {
  const written = new Map<string, string>();
  for (const [anchor, entry] of Object.entries(hold)) {
    const text = targetSpec(entry, props);
    if (text) written.set(anchor, text);
  }
  const entries: string[] = [];
  for (const [anchor, text] of written) {
    const twin = anchor.replace(/_([rl])$/, (_, side: string) => `_${side === "r" ? "l" : "r"}`);
    if (anchor === twin || written.get(twin) !== text) entries.push(`${anchor}: ${text}`);
    else if (anchor.endsWith("_r")) entries.push(`${anchor.slice(0, -2)}: ${text}`);
  }
  return entries.length ? `{${entries.join(", ")}}` : null;
}

/**
 * A pose for rig/motion.yaml: `name:`, the `setup:`, `hold:` and `reach:` of an own pose that keeps holds, one line
 * per joint.
 */
export function poseSpec(
  name: string,
  angles: Angles,
  kept?: { setup: string | null; hold: SavedHold; props: SetupProps; reach?: string[] },
): string {
  const hold = kept && holdSpec(kept.hold, kept.props);
  const legs = kept?.reach ?? [];
  const both = legs.length === 2 && legs.every((thigh) => thigh.startsWith("thigh_"));
  const reach = legs.length && `    reach: [${both ? "thigh" : legs.join(", ")}]`;
  const keeps = [kept?.setup && `    setup: ${kept.setup}`, hold && `    hold: ${hold}`, reach].filter(Boolean);
  const lines = Object.entries(tidyAngles(angles)).map(
    ([joint, a]) =>
      `    ${joint}: {${Object.entries(a)
        .map(([dof, v]) => `${dof}: ${v}`)
        .join(", ")}}`,
  );
  return [`  ${name}:`, ...keeps, ...lines].join("\n") + "\n";
}
