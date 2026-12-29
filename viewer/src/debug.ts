// The debug state: everything needed to rebuild what the viewer shows, as text to paste into a chat.
import type { Theme } from "./engine/backdrop";
import type { SavedHold } from "./engine/holds";
import type {
  ClipSpec,
  Head,
  Mode,
  MotionFile,
  PoseSpec,
  PropSpec,
  TargetSpec,
  Variant,
  Vec3,
  ViewSpec,
} from "./engine/meta";
import { poseOf } from "./engine/motionfile";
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

/** A pose or clip, by its key; `time`: of the clip's frame that an own pose was taken over from. */
export interface UseSource {
  kind: "pose" | "clip";
  name: string;
  time?: number;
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
  scene?: SceneOptions; // states copied before theme and scene were recorded lack both, before the centre of mass or the shading lack that
  layers: Record<string, boolean>;
  head?: Head; // the full model's head, with its face or plain; without it as it is
  highlight: string[]; // structure ids
  hidden?: string[]; // structures taken away, by id; left out where there are none
  stretched?: boolean; // the stretched structures shown; states copied before it was recorded lack it
  use?: boolean; // the muscles in use shown (In use); states copied before it was recorded lack it
  given?: boolean; // the muscles in use as the pose or clip gives them, not worked out; left out when off
  deep?: boolean; // what covers deep muscles shown as glass; left out when off
  useFrom?: UseSource | null; // an own pose: the pose or clip it was taken over from, whose muscles in use it shows
  otherSide?: boolean; // the mirror image shown, an own pose recorded as written; states copied before it was recorded show the side written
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

// A target in the short form of rig/motion/: a prop's id alone, `pin`, else as a motion file writes it.
const short = (target: TargetSpec) =>
  target.pin ? "pin" : Object.keys(target).length === 1 && target.prop ? target.prop : target;

/** Flow style, as YAML writes a mapping or a list on one line. */
function flow(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(flow).join(", ")}]`;
  if (typeof value !== "object" || value === null) return String(value);
  return `{${Object.entries(value)
    .map(([key, v]) => `${key}: ${flow(v)}`)
    .join(", ")}}`;
}

/**
 * A pose for rig/motion.yaml: `name:`, then what `poseOf` writes of the own pose (the `setup`, `hold` and `reach` it
 * keeps, then one line per joint) in the short form. A saved file has the same, in the public form.
 */
export function poseSpec(
  name: string,
  angles: Angles,
  kept?: { setup: string | null; hold: SavedHold; props: PropSpec[]; reach?: string[] },
): string {
  const own = { angles, setup: kept?.setup ?? null, hold: kept?.hold ?? null, reach: kept?.reach ?? [] };
  const { setup, hold, reach, angles: joints = {} } = poseOf(own, kept?.props ?? []);
  const targets = hold && Object.fromEntries(Object.entries(hold).map(([anchor, target]) => [anchor, short(target)]));
  const lines = [
    setup && `    setup: ${setup}`,
    targets && `    hold: ${flow(targets)}`,
    reach && `    reach: ${flow(reach)}`,
    ...Object.entries(joints).map(([joint, rotations]) => `    ${joint}: ${flow(rotations)}`),
  ];
  return [`  ${name}:`, ...lines.filter(Boolean)].join("\n") + "\n";
}
