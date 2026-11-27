import type * as THREE from "three";
import type { UseSource } from "../debug";
import type { Making } from "../engine/making";
import type { Hold, MotionFile, Pose, PoseSpec, PropSpec, Variant, Vec3 } from "../engine/meta";
import type { Opened } from "../engine/motionfile";
import type { Angles } from "../engine/rig";
import type { View } from "../engine/view";

/**
 * The figure's side as the parts of the state in this folder reach it beyond the Viewer's public members: the
 * Viewer's own helpers, and what one part asks of another. The Viewer builds it; each part takes the few it calls.
 */
export interface Side {
  /** The examples as a motion file (`meta.files.motion`): what an opened file builds on. */
  readonly examples: MotionFile;
  /** The camera, its view as the shots name it, and `state.dirty` for a redraw. */
  readonly view: Pick<View, "camera" | "shotView" | "setCamera" | "state">;

  /** Keep what an edit is about to change, for undo; edits of one `kind` in a run are one step (state/undo.ts). */
  record(kind?: string | null): void;
  /** Nothing to undo or redo from here on. */
  clearHistory(): void;

  /** The pose of the opened file the own pose was taken over from, which saving replaces; null for none. */
  origin(): string | null;
  setOrigin(name: string | null): void;
  /** Continue from what is shown as an own pose, with its holds and the legs that reach. */
  takeOver(): void;
  /** An own pose shown as it is given, without placing it by its holds. */
  applyCustom(angles: Angles, rootTranslation: Vec3): void;
  /** An own pose kept by `hold` and the limbs of `reach` where they are in the frame `q` at `root`; else on the floor. */
  keep(angles: Angles, hold: Hold | null, reach: string[], q: THREE.Quaternion[] | null, root: Vec3): void;
  /** The own pose's holds with the feet of the limbs that reach pinned where they are now. */
  keepHolds(): void;
  /** The own pose on the equipment of `setup`, letting go of what it held on props that are gone. */
  putOn(setup: string | null): void;

  /** A clip at a time, else a pose, else the rest pose, each by key. */
  applyPose(clip: string | null, time: number, pose?: string | null): void;
  /** `then` once the clip of `key` can play: at once, or once its frames are placed. */
  whenPlaced(key: string | null, then: () => void): Promise<void>;
  showSetup(name: string | null): void;
  hasSetup(name: string): boolean;
  /** The muscles in use of a pose or clip, repainted where they are shown. */
  showUse(from: UseSource | null): void;
  /** Each figure's clips by key anew, the clip being made among them. */
  setClips(): void;
  /** A file opened on the figures and the stage, or none, and what is shown shown anew. */
  open(opened: Opened | null): void;
  /** A setup of the library on stage, where no example or file before it has its name; false where one has. */
  addSetup(name: string, props: PropSpec[]): boolean;
  /** One model, or both side by side; `keepCamera` where the caller sets the camera. */
  show(variant: Variant, compare: boolean, keepCamera?: boolean): void;
  hasModel(variant: Variant): boolean;
  /** Named angles of whatever is shown. */
  currentAngles(): Angles;
  /** The pose shown on the model drawn. */
  currentPose(): Pose;
  applyLook(): void;
  restretch(): void;
  repaint(): void;

  /** The motion files (state/files.ts): the file a key comes from, and keys as a state names them. */
  fileOf(key: string): { file: Opened; name: string } | null;
  keyOf(kind: "pose" | "clip", ref: string): string;
  refOf(kind: "pose" | "clip", key: string): string;
  takenAlong(file: MotionFile, names: string[]): Record<string, PoseSpec>;
  shelfSetups(): Record<string, { props: PropSpec[] }>;
  /** The props of the setup on stage. */
  props(): PropSpec[];
  /** The clip maker (state/making.svelte.ts) set to a clip from a state, with its chosen key. */
  rebuildMaking(making: Making | null, key: number | null): void;
}
