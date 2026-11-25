// The parts of human-muscle-rig.json the viewer reads; the full contract is schema/metadata.schema.json.

export type Rgb = [number, number, number];
export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number];
export type Lang = "en" | "de";
export type Mode = "normal" | "xray" | "isolate";
/** The full model, or the lighter one beside it (`Meta.variants`). */
export type Variant = "full" | "lite";

export interface Names {
  en: string;
  de?: string;
  la?: string;
}

export interface Layer {
  id: string;
  index: number;
  cells: [number, number];
  defaultColor: Rgb;
}

export interface Structure {
  id: string;
  cell: number;
  layer: string;
  side?: string;
  /** The same structure on the other side of the body. */
  mirror?: string;
  names: Names;
  surface?: string[];
  /** The models on which it has surface of its own; without it, both. */
  variants?: Variant[];
  /** Muscles and tendons that span a joint: their path from bone to bone (engine/stretch.ts). */
  attachments?: Attachment[];
}

/** A point of a path, `offset` from its joint at rest; `wraps`: the joints it turns round on its way there. */
export interface Attachment {
  joint: string;
  offset: Vec3;
  wraps?: { joint: string; radius: number; side: Vec3 }[];
}

export type Region = "upper_body" | "core" | "lower_body" | "whole_body";

export interface Group {
  id: string;
  names: Names;
  structures: string[];
  region: Region;
}

export interface Clip {
  name: string;
  duration: number;
  loop: boolean;
  /** The equipment it is performed on: a key of `Meta.setups`. */
  setup?: string;
  /** What keeps it in place, each from `time` (seconds) until the next (engine/holds.ts). */
  holds?: { time: number; hold: Hold }[];
  /** Example data: the muscles it uses (rig/usage.yaml). */
  use?: Use;
}

/** Rotations by joint name, and a translation added to the root joint's rest position. */
export interface Pose {
  rotations: Record<string, Quat>;
  rootTranslation: Vec3;
  setup?: string;
  hold?: Hold;
  /** Example data: the muscles it uses (rig/usage.yaml). */
  use?: Use;
}

/** Structure ids with an intensity from 0 to 1, by activation role. */
export type Use = Partial<Record<"drives" | "assists" | "holds", Record<string, number>>>;

/**
 * A place on the body: with `joint`, a point `offset` from it at rest; `region`, the surface bound mostly to these
 * joints; `within` (metres), the part of the region that close to the point rests on a plane instead of it.
 */
export interface Anchor {
  joint?: string;
  offset?: Vec3;
  region: string[];
  within?: number;
}

/** Where a hold keeps an anchor; a pin keeps it where it was when the hold began. */
export type HoldTarget =
  | { kind: "pin" }
  | { kind: "point"; prop: string; point: Vec3 }
  | { kind: "line"; prop: string; point: Vec3; axis: Vec3 }
  | { kind: "plane"; prop: string; point: Vec3; normal: Vec3 };

/** By anchor name: where it is held. */
export type Hold = Record<string, HoldTarget>;

/** Equipment: its props as a GLB (paths relative to the metadata), in the figure's world. */
export interface Setup {
  files: { glb: string };
}

export interface Joint {
  name: string;
  parent: string | null;
  position: Vec3;
  /** Named rotation axes, outermost first. */
  dof: Record<string, Vec3>;
  /** Range of motion in degrees: `limit` is hard, `easy` is how far the joint goes before neighbours help. */
  limits?: Record<string, { limit: [number, number]; easy: [number, number] }>;
  /** In-between joint: takes `share` of the rotation of `of`. */
  ease?: { of: string; share: number };
}

export interface Drivers {
  shoulder_rhythm?: { arm: string; from: number; share: number; limit: number; split: Record<string, number> };
  follow?: { joint: string; of: string; point: Vec3 }[];
}

export interface Palette {
  cells: number;
  cellPixels: number;
  rows: number;
  width: number;
  height: number;
  shadeMin: number;
  isolateShadeMin: number;
}

/** The lighter model: one closed part, double-sided, normal view only. Shares joints, clips, poses and cells. */
export interface LiteVariant {
  files: { glb: string; glbMeshopt: string };
  layers: { id: string; index: number }[];
  modes: Mode[];
  doubleSided: boolean;
}

/**
 * Where `deep` structures show through the surface of the `covering` one, painted in the cell `cell` (in the cell
 * range of the covering structure's layer); the rule is in engine/palette.ts.
 */
export interface Patch {
  cell: number;
  covering: string;
  deep: string[];
  variants: Variant[];
}

/** Where a motion file holds an anchor: on a prop or `floor`, with `at` (cylinder) or `face` (box), or `pin`. */
export interface TargetSpec {
  prop?: string;
  at?: number;
  face?: string;
  pin?: boolean;
}

/** A hold as a motion file writes it: by anchor, without `_r` or `_l` for both twins. */
export type HoldSpec = Record<string, TargetSpec>;

/** A pose of a motion file (schema/motion.schema.json). */
export interface PoseSpec {
  /** Degrees by rotation name, by joint, twins or chain. */
  angles?: Record<string, Record<string, number>>;
  /** Degrees for each joint of a chain, bottom to top, by rotation name. */
  chains?: Record<string, Record<string, number[]>>;
  base?: string;
  setup?: string;
  hold?: HoldSpec;
  lift?: number;
  hang?: string[];
  /** Legs, by thigh (`thigh` for both), that bend to their held feet. */
  reach?: string[];
}

/** A key of a clip: time in seconds, pose name and options. */
export interface KeySpec {
  time: number;
  pose: string;
  hold?: HoldSpec;
  reach?: string[];
  pass?: boolean;
  hop?: number;
}

export interface ClipSpec {
  setup?: string;
  loop?: boolean;
  checkAt?: number[];
  keys: KeySpec[];
}

/** A prop as a motion file and the metadata's setups describe it. */
export interface PropSpec {
  id: string;
  kind: "box" | "cylinder";
  at: Vec3;
  size?: Vec3;
  axis?: "x" | "y" | "z";
  radius?: number;
  length?: number;
}

/** Poses, clips and equipment as data: the examples (`Meta.files.motion`) and files of one's own. */
export interface MotionFile {
  poses?: Record<string, PoseSpec>;
  clips?: Record<string, ClipSpec>;
  setups?: Record<string, { props: PropSpec[] }>;
}

export interface Meta {
  name: string;
  version: string;
  attribution: string;
  /** `motion`: the examples as a motion file. */
  files: { glb: string; glbMeshopt: string; motion?: string };
  palette: Palette;
  layers: Layer[];
  variants?: { lite?: LiteVariant };
  patches?: Patch[];
  structures: Structure[];
  groups: Group[];
  joints: Joint[];
  drivers?: Drivers;
  clips: Clip[];
  poses: Record<string, Pose>;
  setups: Record<string, Setup>;
  anchors: Record<string, Anchor>;
  /** Default for "stretched": the path at least `threshold` times its rest length; at `full` its colour is full. */
  stretch?: { threshold: number; full?: number };
}

/** Orthographic camera of a verification shot: azimuth 0 looks at the front, angles in degrees. */
export interface ViewSpec {
  azimuth: number;
  elevation: number;
  center: Vec3;
  height: number;
}
