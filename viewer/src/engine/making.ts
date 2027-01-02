import type { SavedHold } from "./holds";
import type { ClipSpec, Hold, KeySpec, MotionFile, PoseSpec, PropSpec } from "./meta";
import { LONGEST_CLIP, holdSpec, legsSpec } from "./motionfile";

export interface Making {
  name: string;
  clip: ClipSpec;
  poses: Record<string, PoseSpec>;
}

export const STEP = 0.01;

export const keyTime = (time: number) =>
  Math.min(Math.max(0, Number((Math.round(time / STEP) * STEP).toFixed(2))), LONGEST_CLIP);

export function keyOf(time: number, pose: string, hold: SavedHold | null, reach: string[], props: PropSpec[]): KeySpec {
  const written = hold && holdSpec(hold, props);
  return {
    time,
    pose,
    ...(written && Object.keys(written).length && { hold: written }),
    ...(reach.length && { reach: legsSpec(reach) }),
  };
}

function pruned(m: Making): Making {
  const named = new Set(m.clip.keys.map((key) => key.pose));
  return { ...m, poses: Object.fromEntries(Object.entries(m.poses).filter(([name]) => named.has(name))) };
}

function stopping({ pass: _, ...key }: KeySpec): KeySpec {
  return key;
}

const withKeys = (m: Making, keys: KeySpec[]): Making => {
  const { effort: _staleEffort, ...clip } = m.clip;
  const ends = [keys[0], keys.at(-1)];
  const stops = keys.map((key) => (key.pass && ends.includes(key) ? stopping(key) : key));
  return pruned({ ...m, clip: { ...clip, keys: stops } });
};

export function withKey(m: Making, key: KeySpec, pose?: { name: string; spec: PoseSpec }): Making {
  const keys = [...m.clip.keys.filter((k) => k.time !== key.time), key].sort((a, b) => a.time - b.time);
  return withKeys({ ...m, poses: pose ? { ...m.poses, [pose.name]: pose.spec } : m.poses }, keys);
}

export function withoutKey(m: Making, k: number): Making {
  return withKeys(
    m,
    m.clip.keys.filter((_, i) => i !== k),
  );
}

export function movedKey(m: Making, k: number, by: -1 | 1): Making {
  const keys = [...m.clip.keys];
  const [a, b] = [keys[k], keys[k + by]];
  if (!a || !b) return m;
  keys[k] = { ...b, time: a.time };
  keys[k + by] = { ...a, time: b.time };
  return withKeys(m, keys);
}

export function timedKey(m: Making, k: number, time: number): { making: Making; index: number } | null {
  const at = keyTime(time);
  if (m.clip.keys.some((key, i) => i !== k && key.time === at)) return null;
  const moved = { ...m.clip.keys[k], time: at };
  const keys = m.clip.keys.map((key, i) => (i === k ? moved : key)).sort((a, b) => a.time - b.time);
  return { making: withKeys(m, keys), index: keys.indexOf(moved) };
}

export function passedKey(m: Making, k: number, pass: boolean): Making {
  const keys = m.clip.keys.map((key, i) => {
    if (i !== k) return key;
    return pass ? { ...stopping(key), pass: true } : stopping(key);
  });
  return withKeys(m, keys);
}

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

export function lettingGo(key: KeySpec, anchors: { has(name: string): boolean }): string[] {
  const names = (key.letGo ?? []).flatMap((n) => (anchors.has(n) ? [n] : [`${n}_r`, `${n}_l`]));
  return [...new Set(names)];
}

export function withLetGo(m: Making, k: number, names: string[], order: string[]): Making {
  const sorted = [...names].sort((a, b) => order.indexOf(a) - order.indexOf(b));
  const keys = m.clip.keys.map((key, i) => {
    if (i !== k) return key;
    const { letGo: _, ...rest } = key;
    return sorted.length ? { ...rest, letGo: legsSpec(sorted) } : rest;
  });
  return withKeys(m, keys);
}

export type LetGoNo = "last" | "unknown" | "notHeld" | "cannot";

export interface LetGoRefused {
  no: LetGoNo;
  reason?: string;
}

export function letGoNo(held: Hold | undefined, last: boolean, anchor: string): Exclude<LetGoNo, "cannot"> | null {
  if (last) return "last";
  if (!held) return "unknown";
  return anchor in held ? null : "notHeld";
}

export function withSetup(m: Making, setup: string | null): Making {
  const on = <T extends { setup?: string }>(entry: T): T => {
    const { setup: _, ...rest } = entry;
    return (setup ? { ...rest, setup } : rest) as T;
  };
  const poses = Object.fromEntries(Object.entries(m.poses).map(([name, spec]) => [name, on(spec)]));
  return { ...m, clip: on(m.clip), poses };
}

export function withLoop(m: Making, loop: boolean): Making {
  const { loop: _, ...rest } = m.clip;
  return { ...m, clip: loop ? { ...rest, loop } : rest };
}

export function unused(taken: (name: string) => boolean, stem: string, counted = false): string {
  let k = 1;
  const name = () => (k === 1 && !counted ? stem : `${stem}_${k}`);
  while (taken(name())) k++;
  return name();
}

export function withClip(file: MotionFile | null, m: Making): MotionFile {
  const poses = { ...file?.poses, ...m.poses };
  return { ...file, ...(Object.keys(poses).length && { poses }), clips: { ...file?.clips, [m.name]: m.clip } };
}
