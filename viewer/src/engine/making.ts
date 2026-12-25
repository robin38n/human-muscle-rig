// A clip made in the viewer (ADR 26): own poses as keys at their times, played as the reference runtime plays a
// clip of a motion file (`playClip`), and saved with the poses made for it into a motion file in the public form.
import type { SavedHold } from "./holds";
import type { ClipSpec, Hold, KeySpec, MotionFile, PoseSpec, PropSpec } from "./meta";
import { holdSpec, legsSpec } from "./motionfile";

/** A clip being made: as a motion file writes it, with the poses made for its keys. */
export interface Making {
  name: string;
  clip: ClipSpec;
  /** The poses made for its keys, every joint by its own name; a key may name a pose of the file or an example too. */
  poses: Record<string, PoseSpec>;
}

export const STEP = 0.01; // seconds: the times of keys as the viewer writes them

/** A time as the viewer writes it: to `STEP`, not below 0. */
export const keyTime = (time: number) => Math.max(0, Number((Math.round(time / STEP) * STEP).toFixed(2)));

/** A key of an own pose: its time, the pose's name, the hold it keeps (pins included) and its legs that reach. */
export function keyOf(time: number, pose: string, hold: SavedHold | null, reach: string[], props: PropSpec[]): KeySpec {
  const written = hold && holdSpec(hold, props);
  return {
    time,
    pose,
    ...(written && Object.keys(written).length && { hold: written }),
    ...(reach.length && { reach: legsSpec(reach) }),
  };
}

// the poses made for the clip that a key still names
function pruned(m: Making): Making {
  const named = new Set(m.clip.keys.map((key) => key.pose));
  return { ...m, poses: Object.fromEntries(Object.entries(m.poses).filter(([name]) => named.has(name))) };
}

// how hard the muscles work goes with the movement it was worked out from
const withKeys = (m: Making, keys: KeySpec[]): Making => {
  const { effort: _, ...clip } = m.clip;
  return pruned({ ...m, clip: { ...clip, keys } });
};

/** `m` with `key` among its keys in order of time, and `pose` among its poses; a key at that time is replaced. */
export function withKey(m: Making, key: KeySpec, pose?: { name: string; spec: PoseSpec }): Making {
  const keys = [...m.clip.keys.filter((k) => k.time !== key.time), key].sort((a, b) => a.time - b.time);
  return withKeys({ ...m, poses: pose ? { ...m.poses, [pose.name]: pose.spec } : m.poses }, keys);
}

/** `m` without its key `k`, and without the poses made for it that no key names any more. */
export function withoutKey(m: Making, k: number): Making {
  return withKeys(
    m,
    m.clip.keys.filter((_, i) => i !== k),
  );
}

/** Key `k` moved one place earlier (`by` -1) or later (1): it changes places with its neighbour, the times stay. */
export function movedKey(m: Making, k: number, by: -1 | 1): Making {
  const keys = [...m.clip.keys];
  const [a, b] = [keys[k], keys[k + by]];
  if (!a || !b) return m;
  keys[k] = { ...b, time: a.time };
  keys[k + by] = { ...a, time: b.time };
  return withKeys(m, keys);
}

/** Key `k` at another time, in its place in time; null where another key is at that time. */
export function timedKey(m: Making, k: number, time: number): { making: Making; index: number } | null {
  const at = keyTime(time);
  if (m.clip.keys.some((key, i) => i !== k && key.time === at)) return null;
  const moved = { ...m.clip.keys[k], time: at };
  const keys = m.clip.keys.map((key, i) => (i === k ? moved : key)).sort((a, b) => a.time - b.time);
  return { making: withKeys(m, keys), index: keys.indexOf(moved) };
}

/** Key `k` passed (the motion flows through it) or a stop. */
export function passedKey(m: Making, k: number, pass: boolean): Making {
  const keys = m.clip.keys.map((key, i) => {
    if (i !== k) return key;
    const { pass: _, ...rest } = key;
    return pass ? { ...rest, pass: true } : rest;
  });
  return withKeys(m, keys);
}

/**
 * Key `k` with another pose (`name`, made for the clip) and the hold and legs that reach of `key`; its time, whether
 * it passes, its hop and what it lets go of stay.
 */
export function putBack(m: Making, k: number, name: string, spec: PoseSpec, key: KeySpec): Making {
  const { time, pass, hop, letGo } = m.clip.keys[k];
  const { hold, reach } = key;
  const keys = [...m.clip.keys];
  keys[k] = {
    time,
    pose: name,
    ...(hold && { hold }),
    ...(reach && { reach }),
    ...(pass && { pass }),
    ...(hop && { hop }),
    ...(letGo && { letGo }),
  };
  return withKeys({ ...m, poses: { ...m.poses, [name]: spec } }, keys);
}

/** The anchors a key lets go of, each by its own name: a name without a side stands for both twins (`keys.ts`). */
export function lettingGo(key: KeySpec, anchors: { has(name: string): boolean }): string[] {
  const names = (key.letGo ?? []).flatMap((n) => (anchors.has(n) ? [n] : [`${n}_r`, `${n}_l`]));
  return [...new Set(names)];
}

/**
 * Key `k` letting go of `names` (anchors by their own name, in the order of `order`; twins are written as one name;
 * none leaves no `letGo`). The key's pose and hold stay.
 */
export function withLetGo(m: Making, k: number, names: string[], order: string[]): Making {
  const sorted = [...names].sort((a, b) => order.indexOf(a) - order.indexOf(b));
  const keys = m.clip.keys.map((key, i) => {
    if (i !== k) return key;
    const { letGo: _, ...rest } = key;
    return sorted.length ? { ...rest, letGo: legsSpec(sorted) } : rest;
  });
  return withKeys(m, keys);
}

/**
 * Why a key cannot let go of an anchor: it is the last key, the clip is not played so what it holds is not known, the
 * key does not hold it, or the clip cannot be played with it let go (`reason`: the runtime's message).
 */
export type LetGoNo = "last" | "unknown" | "notHeld" | "cannot";

/** A refusal of a key's letting go: why, and where the clip cannot be played, the runtime's reason. */
export interface LetGoRefused {
  no: LetGoNo;
  reason?: string;
}

/**
 * Why key `k` cannot let go of an anchor before the clip is played with it let go, or null: the last key (a later key
 * has to follow), a clip not played so that `held`, the hold at the key before it lets go, is not known, and an anchor
 * the key does not hold. These are the format's errors that the key alone decides (keys.ts); the rest (a clip that
 * flies to its end, or comes down on pins alone, ADR 37) the playing says.
 */
export function letGoNo(held: Hold | undefined, last: boolean, anchor: string): Exclude<LetGoNo, "cannot"> | null {
  if (last) return "last";
  if (!held) return "unknown";
  return anchor in held ? null : "notHeld";
}

/** The clip on the equipment of `setup` (none: null), with the poses made for it. */
export function withSetup(m: Making, setup: string | null): Making {
  const on = <T extends { setup?: string }>(entry: T): T => {
    const { setup: _, ...rest } = entry;
    return (setup ? { ...rest, setup } : rest) as T;
  };
  const poses = Object.fromEntries(Object.entries(m.poses).map(([name, spec]) => [name, on(spec)]));
  return { ...m, clip: on(m.clip), poses };
}

/** The clip looping or not. */
export function withLoop(m: Making, loop: boolean): Making {
  const { loop: _, ...rest } = m.clip;
  return { ...m, clip: loop ? { ...rest, loop } : rest };
}

/** A name for a new clip or pose: `stem` (or `stem_2`, …), else `stem_1`, … where `counted`; not one `taken`. */
export function unused(taken: (name: string) => boolean, stem: string, counted = false): string {
  let k = 1;
  const name = () => (k === 1 && !counted ? stem : `${stem}_${k}`);
  while (taken(name())) k++;
  return name();
}

/** `file` with the clip in it and the poses made for it, each in the place of one of the same name. */
export function withClip(file: MotionFile | null, m: Making): MotionFile {
  const poses = { ...file?.poses, ...m.poses };
  return { ...file, ...(Object.keys(poses).length && { poses }), clips: { ...file?.clips, [m.name]: m.clip } };
}
