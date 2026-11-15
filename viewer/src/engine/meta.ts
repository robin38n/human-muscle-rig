// The parts of human-muscle-rig.json the viewer reads; the full contract is schema/metadata.schema.json.

export type Rgb = [number, number, number];
export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number];
export type Lang = "en" | "de";
export type Mode = "normal" | "xray" | "isolate";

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
  names: Names;
  surface?: string[];
}

export interface Group {
  id: string;
  names: Names;
  structures: string[];
}

export interface Clip {
  name: string;
  duration: number;
}

/** Rotations by joint name, and a translation added to the root joint's rest position. */
export interface Pose {
  rotations: Record<string, Quat>;
  rootTranslation: Vec3;
}

export interface Joint {
  name: string;
  parent: string | null;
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

export interface Meta {
  attribution: string;
  files: { glb: string; glbMeshopt: string };
  palette: Palette;
  layers: Layer[];
  structures: Structure[];
  groups: Group[];
  joints: Joint[];
  clips: Clip[];
  poses: Record<string, Pose>;
}

/** Orthographic camera of a verification shot: azimuth 0 looks at the front, angles in degrees. */
export interface ViewSpec {
  azimuth: number;
  elevation: number;
  center: Vec3;
  height: number;
}
