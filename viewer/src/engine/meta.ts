export type Rgb = [number, number, number];
export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number];
export type Lang = "en" | "de";
export type Mode = "normal" | "xray" | "isolate";
export type Variant = "full" | "lite";
export type Head = "face" | "plain";

export interface Names {
  en: string;
  de?: string;
  la?: string;
}

export interface Layer {
  id: string;
  index: number;
  cells: [number, number];
  moreCells?: [number, number][];
  defaultColor: Rgb;
  /** The layer it is shown with, where it is no choice of its own: a part of the face or of a limb with its layer. */
  with?: string;
  /** The names of its morph targets (engine/forms.ts). */
  shapes?: string[];
}

/** The shapes of a region on one side of the body, and what tells how much of each a pose takes (engine/forms.ts). */
export interface Shape {
  id: string;
  names: string[];
  joints: string[];
  /** For each measure of how far two poses are apart: by each joint alone, and by all where there are several. */
  width: number[];
  /** For each measure one for each joint. */
  scale: number[][];
  /** Local rotations of its joints in the poses the shapes were made from. */
  poses: Quat[][];
  offset: number[];
  /** For each pose one for each shape. */
  factors: number[][];
}

/** The layers one can choose from: a part that is shown with another is none. */
export const layersOf = (meta: Meta): Layer[] => meta.layers.filter((layer) => !layer.with);

export interface Structure {
  id: string;
  cell: number;
  layer: string;
  /** The part that holds it where that is not its layer's: of the face's file (`Meta.face`) or of a limb. */
  part?: string;
  defaultColor?: Rgb;
  side?: string;
  mirror?: string;
  names: Names;
  surface?: string[];
  variants?: Variant[];
  attachments?: Attachment[];
}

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
  setup?: string;
  holds?: { time: number; hold: Hold }[];
  use?: Use;
  effort?: Effort;
}

export interface Pose {
  rotations: Record<string, Quat>;
  rootTranslation: Vec3;
  setup?: string;
  hold?: Hold;
  use?: Use;
}

export type Use = Partial<Record<"drives" | "assists" | "holds", Record<string, number>>>;

export type Effort = Record<string, number[]>;

export interface Anchor {
  joint?: string;
  offset?: Vec3;
  region: string[];
  within?: number;
  facing?: Vec3;
  along?: Vec3;
  back?: Vec3;
}

export type HoldTarget =
  | { kind: "pin" }
  | { kind: "body"; anchor: string }
  | { kind: "point"; prop: string; point: Vec3; tilt?: number; from?: number }
  | { kind: "line"; prop: string; point: Vec3; axis: Vec3 }
  | { kind: "plane"; prop: string; point: Vec3; normal: Vec3 };

export type Hold = Record<string, HoldTarget>;

export interface Setup {
  files: { glb: string };
  props?: PropSpec[];
}

export interface Joint {
  name: string;
  parent: string | null;
  mirror: string;
  position: Vec3;
  dof: Record<string, Vec3>;
  limits?: Record<string, { limit: [number, number]; easy: [number, number] }>;
  ease?: { of: string; share: number };
  keeps?: string;
  driven?: true;
}

export type RotationSum = Record<string, number>;

export interface RuleTable {
  by: RotationSum[];
  at: number[][];
  easy?: number | number[] | number[][];
  limit: number | number[] | number[][];
}

export interface JointRule {
  name: string;
  parts: { of: RotationSum; min?: RuleTable[]; max?: RuleTable[] }[];
  until?: { easy?: number; limit: number };
  period?: number;
}

export interface JointRules {
  arms: Record<string, { bone: Vec3; fore: Vec3 }>;
  rules: JointRule[];
}

export interface Contact {
  shapes: { name: string; joint: string; ends: [Vec3, Vec3]; radius: number }[];
  pairs: { overlap: number; of: [string, string][] }[];
}

export interface Drivers {
  shoulder_rhythm?: { arm: string; from: number; share: number; limit: number; split: Record<string, number> };
  with?: Record<string, Record<string, number>>;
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

export interface LiteVariant {
  files: { glb: string; glbMeshopt: string };
  layers: { id: string; index: number }[];
  modes: Mode[];
  doubleSided: boolean;
}

export interface Face {
  files: { glbMeshopt: string };
  layers: Layer[];
  replaces: string[];
}

export interface Patch {
  cell: number;
  covering: string;
  deep: string[];
  variants: Variant[];
}

export interface TargetSpec {
  prop?: string;
  at?: number;
  face?: string;
  swing?: [number, number];
  tilt?: number;
  pin?: boolean;
  anchor?: string;
}

export interface AnchorSpec {
  joint?: string;
  at?: Vec3;
  facing?: Vec3;
  region?: string[];
  within?: number;
}

export type HoldSpec = Record<string, TargetSpec>;

export interface PoseSpec {
  angles?: Record<string, Record<string, number>>;
  chains?: Record<string, Record<string, number[]>>;
  base?: string;
  setup?: string;
  hold?: HoldSpec;
  lift?: number;
  hang?: string[];
  reach?: string[];
  plumb?: boolean;
  step?: boolean;
  use?: Use;
}

export interface KeySpec {
  time: number;
  pose: string;
  hold?: HoldSpec;
  reach?: string[];
  pass?: boolean;
  hop?: number;
  letGo?: string[];
  plumb?: boolean;
}

export interface ClipSpec {
  setup?: string;
  loop?: boolean;
  checkAt?: number[];
  keys: KeySpec[];
  use?: Use;
  effort?: Effort;
}

export interface Finish {
  color: Vec3;
  deep?: Vec3;
  dark?: { color: Vec3; deep?: Vec3 };
  metalness: number;
  roughness: number;
}

export type PropSpec = BoxProp | CylinderProp | RingProp | BandProp;

interface PropBase {
  id: string;
  at: Vec3;
  finish?: string;
}

export interface BoxProp extends PropBase {
  kind: "box";
  size: Vec3;
  edge?: number;
}

export interface CylinderProp extends PropBase {
  kind: "cylinder";
  axis: "x" | "y" | "z";
  radius: number;
  length: number;
  edge?: number;
  bend?: number;
}

export interface RingProp extends PropBase {
  kind: "ring";
  strap: number;
  radius: number;
  tube: number;
}

export interface BandProp extends PropBase {
  kind: "band";
  anchor: string;
  length: number;
  longest: number;
  radius: number;
}

export interface MotionFile {
  body?: string;
  poses?: Record<string, PoseSpec>;
  clips?: Record<string, ClipSpec>;
  setups?: Record<string, { props: PropSpec[] }>;
  anchors?: Record<string, AnchorSpec>;
}

export interface PortPose {
  angles: Record<string, Record<string, number>>;
  solved: Record<string, Quat>;
  turn: Quat;
  rotations: Record<string, Quat>;
  rootTranslation: Vec3;
  setup?: string;
  hold?: Hold;
  rings?: Record<string, { ring: { translation: Vec3; rotation: Quat }; strap: { rotation: Quat; stretch: number } }>;
  bands?: Record<string, { from: Vec3; to: Vec3; radius: number }>;
}

export interface PortClip {
  fps: number;
  frames: number;
  lift: number[];
  sampled: Record<string, Quat[]>;
  setup?: string;
  holds?: { time: number; hold: Hold }[];
  reach?: { time: number; reach: string[] }[];
  plumb?: { time: number; plumb: boolean }[];
  turns: Quat[];
  rotations: Record<string, Quat[]>;
  rootTranslation: Vec3[];
}

/**
 * Reference data for ports of the pose rules (`Meta.files.ports`): a motion file and what the pipeline makes of
 * it. `surfaces` gives the rule for the surface points of the floor rule and of the holds on a plane: in each
 * layer of the GLB its first `vertices`. For the floor, count every `floorStep`-th before the layers were split.
 */
export interface PortsFile {
  motion: MotionFile;
  surfaces: {
    vertices: Record<string, number>;
    floorStep: number;
    floorRuns?: Record<string, [number, number][]>;
    points: Record<string, number>;
  };
  poses: Record<string, PortPose>;
  clips: Record<string, PortClip>;
  limits?: {
    poses: Record<string, Partial<Record<"easy" | "limit", { rule: string; of: string[]; by: number }[]>>>;
    room: { pose: string; joint: string; rotation: string; limit: [number, number]; easy: [number, number] }[];
  };
}

export interface MusclesSpec {
  lines: { muscle: string; newtons: number; path: { joint: string; offset: Vec3; winds?: WindSpec[] }[] }[];
  knuckles: Record<string, number>;
  hidden: string[];
}

export type WindSpec = { joint: string; radius: number } & ({ side: Vec3 } | { axis: Vec3; rest: number });

export interface Fibre {
  strength: number;
  fibre?: number;
  best?: number;
  reach?: number;
}

export interface StretchedTissue {
  part: string;
  what: string;
  most: number;
  rest: number;
  pulls: { torque: number; by: Record<string, number> }[];
}

export interface WorkSpec {
  weight: number;
  fibres: Fibre[];
  least: number;
  fastest: number;
  tissue: StretchedTissue[];
  volumes: number[];
  slack: number;
  touch: number;
  friction: number;
  along: { palm: number; fingers: number };
  turn: number;
  costs: Record<"bone" | "ligament" | "straight" | "leaning" | "bar" | "turn" | "slack", number>;
  head: number;
  ribs: Vec3[];
  collarbone: { free: number; held: number; most: number }[];
  socket: { out: Vec3; up: Vec3; rim: Record<"up" | "down" | "front" | "back", number>; capsule: number };
  stops: { part: string; joint: string; free: number; held: number; torque: number; most?: number }[];
  with: Record<string, string[]>;
  skin: Record<string, Vec3[]>;
}

export interface Meta {
  name: string;
  version: string;
  attribution: string;
  files: { glb: string; glbMeshopt: string; motion?: string; ports?: string; notice?: string };
  palette: Palette;
  /** The parts of the file: the layers, and what of them has shapes apart (`with`). */
  layers: Layer[];
  shapes?: Shape[];
  variants?: { lite?: LiteVariant };
  face?: Face;
  patches?: Patch[];
  structures: Structure[];
  groups: Group[];
  joints: Joint[];
  chains?: Record<string, string[]>;
  drivers?: Drivers;
  jointRules?: JointRules;
  contact?: Contact;
  clips: Clip[];
  poses: Record<string, Pose>;
  setups: Record<string, Setup>;
  finishes?: Record<string, Finish>;
  anchors: Record<string, Anchor>;
  masses?: { segment: string; joint: string; share: number; offset: Vec3; rod?: Vec3 }[];
  muscles?: MusclesSpec;
  work?: WorkSpec;
  stretch?: { threshold: number; full?: number };
}

export interface ViewSpec {
  azimuth: number;
  elevation: number;
  center: Vec3;
  height: number;
}

export function withoutOn({ face, structures }: Meta, head: Head): string[] {
  if (!face) return [];
  return head === "face" ? face.replaces : structures.filter((s) => s.part).map((s) => s.id);
}
