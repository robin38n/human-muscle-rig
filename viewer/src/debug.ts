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
  point: Vec3;
  vertex: number;
  rest: Vec3;
}

export interface UseSource {
  kind: "pose" | "clip";
  name: string;
  time?: number;
}

export const nameOf = (key: string) => key.slice(key.lastIndexOf("/") + 1);

export interface DebugState {
  about: string;
  model: { name: string; version: string; file: string };
  variant?: Variant;
  compare?: boolean;
  compareBodies?: boolean;
  viewport: [number, number];
  camera: CameraState;
  view: ViewSpec;
  mode: Mode;
  opacity: number;
  theme?: Theme;
  scene?: SceneOptions;
  layers: Record<string, boolean>;
  head?: Head;
  highlight: string[];
  hidden?: string[];
  stretched?: boolean;
  use?: boolean;
  given?: boolean;
  deep?: boolean;
  useFrom?: UseSource | null;
  otherSide?: boolean;
  roles?: Partial<Record<Role, string[] | Record<string, number>>>;
  pose: string | null;
  clip: { name: string; time: number } | null;
  setup?: string | null;
  hold?: SavedHold;
  reach?: string[];
  angles: Angles;
  rootTranslation: Vec3;
  marks: Mark[];
  file?: { name: string; motion: MotionFile };
  making?: Made | null;
}

export interface Made {
  name: string;
  clip: ClipSpec;
  poses: Record<string, PoseSpec>;
  key: number | null;
}

export const ABOUT = "human-muscle-rig viewer state: hmr.setState(state) or tools/viewer-state.mjs rebuilds this view";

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
  shows: "clip" | "pose" | "own";
  camera: { azimuth: number; elevation: number; distance: number };
  angles: { joint: string; values: string }[];
}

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

const short = (target: TargetSpec) =>
  target.pin ? "pin" : Object.keys(target).length === 1 && target.prop ? target.prop : target;

function flow(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(flow).join(", ")}]`;
  if (typeof value !== "object" || value === null) return String(value);
  return `{${Object.entries(value)
    .map(([key, v]) => `${key}: ${flow(v)}`)
    .join(", ")}}`;
}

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
