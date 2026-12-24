// The parts of human-muscle-rig.json the viewer reads; the full contract is schema/metadata.schema.json.

export type Rgb = [number, number, number];
export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number];
export type Lang = "en" | "de";
export type Mode = "normal" | "xray" | "isolate";
/** The full model, or the lighter one beside it (`Meta.variants`). */
export type Variant = "full" | "lite";
/** The full model's head: with its face (`Meta.face`), its hair as it is or cropped to the skin, or the plain, smooth one. */
export type Head = "face" | "cropped" | "plain";

export interface Names {
  en: string;
  de?: string;
  la?: string;
}

export interface Layer {
  id: string;
  index: number;
  cells: [number, number];
  /** Further ranges of its cells, each first and last, beside `cells`. */
  moreCells?: [number, number][];
  defaultColor: Rgb;
  /** The layer it is shown with, where it is no choice of its own: a part of the face with its layer, the hair with the skin. */
  with?: string;
  /** The structures left out while it shows: the smooth head's skin has them. */
  replaces?: string[];
  /** Drawn from both sides: the hair, whose locks and lashes are single sheets. */
  doubleSided?: boolean;
}

export interface Structure {
  id: string;
  cell: number;
  layer: string;
  /** The part of the face's file that holds it (`Meta.face`). */
  part?: string;
  /** The colour of its cell where it is not its layer's: the parts of the face, hair and nails. */
  defaultColor?: Rgb;
  /** By channel, the share of its colour left where it is darkest, where that is not `Palette.shadeMin`. */
  shadeMin?: Rgb;
  /** From the share `from` of its shades up its colour passes into that of another structure. */
  fades?: { into: string; from: number };
  side?: string;
  /** The same structure on the other side of the body. */
  mirror?: string;
  names: Names;
  surface?: string[];
  /** The models on which it has surface of its own; without it, both. */
  variants?: Variant[];
  /** Muscles and tendons that span a joint: their path from bone to bone (engine/stretch.ts). */
  attachments?: Attachment[];
  /** What the fat hides at rest: the fat's structures over it, while all of them are shown it is left out. */
  coveredBy?: string[];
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
  /** The muscles it uses: of an example those of rig/usage.yaml. */
  use?: Use;
  /** How hard they work as it goes on: of an example as its motion file has it (`Meta.files.motion`). */
  effort?: Effort;
}

/** Rotations by joint name, and a translation added to the root joint's rest position. */
export interface Pose {
  rotations: Record<string, Quat>;
  rootTranslation: Vec3;
  setup?: string;
  hold?: Hold;
  /** The muscles it uses: of an example those of rig/usage.yaml. */
  use?: Use;
}

/** Structure ids with an intensity from 0 to 1, by activation role; without any, no muscle has to work. */
export type Use = Partial<Record<"drives" | "assists" | "holds", Record<string, number>>>;

/** How hard muscles work over a clip, by structure id: in percent, at even steps from its first frame to its last. */
export type Effort = Record<string, number[]>;

/**
 * A place on the body: with `joint`, a point `offset` from it at rest; `region`, the surface bound mostly to these
 * joints; `within` (metres), the part of the region that close to the point rests on a plane instead of it; `facing`,
 * the unit direction at rest in which the skin at the point faces out of the body.
 */
export interface Anchor {
  joint?: string;
  offset?: Vec3;
  region: string[];
  within?: number;
  facing?: Vec3;
  /** A hand's place on a bar or a ring: the line of the hand its tube lies along, at rest. */
  along?: Vec3;
  /** And the direction out of the back of the hand, at rest. */
  back?: Vec3;
}

/**
 * Where a hold keeps an anchor; a pin keeps it where it was when the hold began; `body` on another anchor of the same
 * body, which moves nothing: the pose meets it by its angles.
 */
export type HoldTarget =
  | { kind: "pin" }
  | { kind: "body"; anchor: string }
  // `tilt` on a ring: degrees it leans off its strap; `from`: the time it moves here from where the hold before held it
  | { kind: "point"; prop: string; point: Vec3; tilt?: number; from?: number }
  | { kind: "line"; prop: string; point: Vec3; axis: Vec3 }
  | { kind: "plane"; prop: string; point: Vec3; normal: Vec3 };

/** By anchor name: where it is held. */
export type Hold = Record<string, HoldTarget>;

/** Equipment: its props as a GLB (paths relative to the metadata), in the figure's world, and as data. */
export interface Setup {
  files: { glb: string };
  props?: PropSpec[];
}

export interface Joint {
  name: string;
  parent: string | null;
  /** The same joint on the other side of the body; itself on the midline. */
  mirror: string;
  position: Vec3;
  /** Named rotation axes, outermost first. */
  dof: Record<string, Vec3>;
  /** Range of motion in degrees: `limit` is hard, `easy` is how far the joint goes before neighbours help. */
  limits?: Record<string, { limit: [number, number]; easy: [number, number] }>;
  /** In-between joint: takes `share` of the rotation of `of`. */
  ease?: { of: string; share: number };
  /** Rides on its parent's bone for the muscles that cross the shoulder: keeps the orientation of this joint. */
  keeps?: string;
  /** Turned by a rule under `drivers` alone. */
  driven?: true;
}

/** Named rotations (`joint.rotation`, or an upper arm's `lift`, `plane`, `turn`, `rhythm`) with a weight each. */
export type RotationSum = Record<string, number>;

/** An end of a rule, or a part of one, read off by the sums `by` at the entries of `at` (docs/INTEGRATION.md). */
export interface RuleTable {
  by: RotationSum[];
  at: number[][];
  easy?: number | number[] | number[][];
  limit: number | number[] | number[][];
}

/** What the rotations of a pose leave each other. */
export interface JointRule {
  name: string;
  parts: { of: RotationSum; min?: RuleTable[]; max?: RuleTable[] }[];
  until?: { easy?: number; limit: number };
  period?: number;
}

export interface JointRules {
  /** By upper arm, in the rest pose: the way it points and the way the forearm bent to 90 points. */
  arms: Record<string, { bone: Vec3; fore: Vec3 }>;
  rules: JointRule[];
}

/** Capsules that stand for the body, and how far two of them may overlap. */
export interface Contact {
  shapes: { name: string; joint: string; ends: [Vec3, Vec3]; radius: number }[];
  pairs: { overlap: number; of: [string, string][] }[];
}

export interface Drivers {
  shoulder_rhythm?: { arm: string; from: number; share: number; limit: number; split: Record<string, number> };
  /** Rotations (`joint.rotation`) that others of the same side bring with them: a share of each. */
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

/** The lighter model: one closed part, double-sided, normal view only. Shares joints, clips, poses and cells. */
export interface LiteVariant {
  files: { glb: string; glbMeshopt: string };
  layers: { id: string; index: number }[];
  modes: Mode[];
  doubleSided: boolean;
}

/** The skin and the fat beneath it, over the full model on the same skeleton: never what the figure stands on. */
export interface Cover {
  files: { glbMeshopt: string };
  layers: Layer[];
  morphs: MorphRule[];
}

/** How much of a morph target a pose takes: an entry of a joint's rotation as another sees it, less that at rest. */
export interface MorphRule {
  name: string;
  joint: string;
  against: string;
  row: number;
  column: number;
}

/** What makes the face, beside the figure on the same skeleton: each layer's share of it a part. */
export interface Face {
  files: { glbMeshopt: string };
  layers: Layer[];
  /** The smooth head, left out while the face shows. */
  replaces: string[];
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

/**
 * Where a motion file holds an anchor: on a prop or `floor`, with `at` (cylinder), `face` (box) or `swing` and `tilt`
 * (ring), `pin`, or on another `anchor` of the same body.
 */
export interface TargetSpec {
  prop?: string;
  at?: number;
  face?: string;
  swing?: [number, number];
  tilt?: number;
  pin?: boolean;
  anchor?: string;
}

/** A place of a motion file's own, as rig/anchors.yaml writes one (right side for twins). */
export interface AnchorSpec {
  joint?: string;
  at?: Vec3;
  facing?: Vec3;
  region?: string[];
  within?: number;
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
  /** Placed by gravity: turned about the axis its hold leaves free until its centre of mass is plumb under or over it. */
  plumb?: boolean;
  /** A step of the file's clips, nothing to show by itself: no list names it. */
  step?: boolean;
  /** The muscles it uses, by structure id, one without its side for both. */
  use?: Use;
}

/** A key of a clip: time in seconds, pose name and options. */
export interface KeySpec {
  time: number;
  pose: string;
  hold?: HoldSpec;
  reach?: string[];
  pass?: boolean;
  hop?: number;
  /** Anchors held at this key that are let go from the frame after it, named as in `hold`. */
  letGo?: string[];
  /** This key's frame placed by gravity, as a pose's `plumb`; without it, as its pose has it. */
  plumb?: boolean;
}

export interface ClipSpec {
  setup?: string;
  loop?: boolean;
  checkAt?: number[];
  keys: KeySpec[];
  /** The muscles it uses, and how hard they work as it goes on: by structure id, one without its side for both. */
  use?: Use;
  effort?: Effort;
}

/** What a prop is made of, as it looks: colours in sRGB, 0 to 255. */
export interface Finish {
  color: Vec3;
  /** Of what lies back in it: the joints of concrete, the hand slot of a wooden box. */
  deep?: Vec3;
  /** Both in a dark scene. */
  dark?: { color: Vec3; deep?: Vec3 };
  metalness: number;
  roughness: number;
}

/** A prop as a motion file and the metadata's setups describe it. */
export type PropSpec = BoxProp | CylinderProp | RingProp | BandProp;

interface PropBase {
  id: string;
  at: Vec3;
  /** What it is made of (`Meta.finishes`), or `none`: a mark for a hold, not drawn. */
  finish?: string;
}

export interface BoxProp extends PropBase {
  kind: "box";
  size: Vec3;
  /** Metres by which its edges are rounded, as a cylinder's. */
  edge?: number;
}

export interface CylinderProp extends PropBase {
  kind: "cylinder";
  axis: "x" | "y" | "z";
  radius: number;
  length: number;
  edge?: number;
  /** A bar whose ends turn down in a quarter circle of this radius, and each of its legs. */
  bend?: number;
}

/** `strap`: its strap's length from `at` down to the ring; `radius`: to the middle of its tube, whose own is `tube`. */
export interface RingProp extends PropBase {
  kind: "ring";
  strap: number;
  radius: number;
  tube: number;
}

/** From `at`, its fixed end, to the `anchor` it is tied to; `length` and `radius` at rest, stretched to `longest` at most. */
export interface BandProp extends PropBase {
  kind: "band";
  anchor: string;
  length: number;
  longest: number;
  radius: number;
}

/** Poses, clips and equipment as data: the examples (`Meta.files.motion`) and files of one's own. */
export interface MotionFile {
  /** The body the file is written on, where it is not the male one. */
  body?: string;
  poses?: Record<string, PoseSpec>;
  clips?: Record<string, ClipSpec>;
  setups?: Record<string, { props: PropSpec[] }>;
  /** Places of the file's own, beside the metadata's anchors (`placesOf` in engine/holds.ts). */
  anchors?: Record<string, AnchorSpec>;
}

/** A pose of the reference data for ports: each step of the pipeline's way from its angles to its place. */
export interface PortPose {
  /** The angles of every joint, twins, chains and `base` spelled out. */
  angles: Record<string, Record<string, number>>;
  /** Local rotations after the solve, before placement; a joint not listed stays at rest. */
  solved: Record<string, Quat>;
  /** The turn the placement puts on top of the root's rotation. */
  turn: Quat;
  /** The result, as `Meta.poses` has it: with the turn and the legs that reach. */
  rotations: Record<string, Quat>;
  rootTranslation: Vec3;
  setup?: string;
  hold?: Hold;
  /** By ring of the setup: its nodes `ring` and `strap` as drawn (engine/rings.ts), under the ring's node at `at`. */
  rings?: Record<string, { ring: { translation: Vec3; rotation: Quat }; strap: { rotation: Quat; stretch: number } }>;
  /** By band of the setup: its ends (world) and its radius as drawn (engine/bands.ts). */
  bands?: Record<string, { from: Vec3; to: Vec3; radius: number }>;
}

/** A clip of the reference data for ports: its frames sampled from the keys, and placed. */
export interface PortClip {
  fps: number;
  frames: number;
  /** Metres above the floor of each frame without holds (`lift`, `hop`). */
  lift: number[];
  /** Local rotations of each frame as sampled, by joint; a joint not listed stays at rest. */
  sampled: Record<string, Quat[]>;
  setup?: string;
  holds?: { time: number; hold: Hold }[];
  /** The limbs that reach, by thigh and upper arm joint, each from `time` until the next. */
  reach?: { time: number; reach: string[] }[];
  /** The keys that stop, each with whether gravity places it (`plumb`), where some are. */
  plumb?: { time: number; plumb: boolean }[];
  turns: Quat[];
  /** Local rotations of each frame placed: with its turn and the legs that reach. */
  rotations: Record<string, Quat[]>;
  rootTranslation: Vec3[];
}

/**
 * Reference data for ports of the pose rules (`Meta.files.ports`): a motion file and what the pipeline makes of
 * it. `surfaces` gives the rule for the surface points of the floor rule and of the holds on a plane: in each
 * layer of the GLB its first `vertices`, of those every `floorStep`-th for the floor; `points` counts them.
 */
export interface PortsFile {
  motion: MotionFile;
  surfaces: { vertices: Record<string, number>; floorStep: number; points: Record<string, number> };
  poses: Record<string, PortPose>;
  clips: Record<string, PortClip>;
  /** What a body can take (engine/limits.ts): by pose and level what it lies outside of, and how far some rotations go. */
  limits?: {
    poses: Record<string, Partial<Record<"easy" | "limit", { rule: string; of: string[]; by: number }[]>>>;
    room: { pose: string; joint: string; rotation: string; limit: [number, number]; easy: [number, number] }[];
  };
}

export interface Meta {
  name: string;
  version: string;
  attribution: string;
  /** `motion`: the examples as a motion file; `ports`: reference data for ports of the pose rules; `notice`: the credit. */
  files: { glb: string; glbMeshopt: string; motion?: string; ports?: string; notice?: string };
  palette: Palette;
  layers: Layer[];
  variants?: { lite?: LiteVariant };
  face?: Face;
  cover?: Cover;
  patches?: Patch[];
  structures: Structure[];
  groups: Group[];
  joints: Joint[];
  /** Runs of joints that one entry of a pose sets, bottom to top. */
  chains?: Record<string, string[]>;
  drivers?: Drivers;
  jointRules?: JointRules;
  contact?: Contact;
  clips: Clip[];
  poses: Record<string, Pose>;
  setups: Record<string, Setup>;
  /** What props are made of, by the word of their `finish`; metadata before 1.1.0 lists none. */
  finishes?: Record<string, Finish>;
  anchors: Record<string, Anchor>;
  /** The body's mass by segment: each one's share, the joint carrying its centre, the centre's offset from it at rest. */
  masses?: { segment: string; joint: string; share: number; offset: Vec3 }[];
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

/** The full model's layers, then those of the cover over them. */
export const layersOf = (meta: Meta): Layer[] => [...meta.layers, ...(meta.cover?.layers ?? [])];

/** The layers one can choose. */
export const choicesOf = (meta: Meta): Layer[] => layersOf(meta).filter((l) => !l.with);

/** The structures a head leaves out of the full model and what lies beside it. */
export function withoutOn({ face, cover, structures }: Meta, head: Head): string[] {
  if (!face) return [];
  if (head !== "plain") return [...face.replaces, ...(head === "cropped" ? ["hair"] : [])];
  const over = cover?.layers.flatMap((l) => l.replaces ?? []) ?? [];
  return [...structures.filter((s) => s.part).map((s) => s.id), ...over];
}
