import { nameOf } from "../debug";
import { type Played, reachOf, reaching } from "../engine/keys";
import {
  type LetGoRefused,
  type Making,
  keyOf,
  keyTime,
  letGoNo,
  lettingGo,
  movedKey,
  passedKey,
  putBack,
  timedKey,
  unused,
  withKey,
  withLetGo,
  withLoop,
  withSetup,
  withoutKey,
} from "../engine/making";
import type { Clip, Hold, MotionFile, PoseSpec } from "../engine/meta";
import { based, isName, legsSpec, played, poseOf, resolved, spelled } from "../engine/motionfile";
import type { Angles } from "../engine/rig";
import { frameOf } from "../engine/rings";
import { fold } from "../selection";
import type { Viewer } from "../state.svelte";
import type { Figure } from "./figure.svelte";
import { FILE, MAKING } from "./names";
import type { Snapshot } from "./undo";

export const clipName = (typed: string) =>
  fold(typed)
    .trim()
    .replace(/[^a-z0-9_]+/g, "_")
    .replace(/^[^a-z]+/, "");

type Uses = Pick<Viewer, "playing" | "loop" | "closeClip" | "setOtherSide">;

export interface MakerHooks {
  record(): void;
}

export class ClipMaker {
  making = $state.raw<Making | null>(null);
  made = $state.raw<(Clip & { frames: Played }) | null>(null);
  madeProblem = $state("");
  key = $state<number | null>(null);
  #keyPose: { pose: string; angles: Angles } | null = null;
  #from: string | null = null;
  #viewer: Uses;
  #figure: Figure;
  #hooks: MakerHooks;

  constructor(viewer: Uses, figure: Figure, hooks: MakerHooks) {
    this.#viewer = viewer;
    this.#figure = figure;
    this.#hooks = hooks;
  }

  get madeKey(): string | null {
    return this.making && MAKING + this.making.name;
  }

  makeClip(from: string | null = null) {
    const at = from === null ? null : this.#figure.motion.fileOf(from);
    const example = from === null || from.includes("/") ? undefined : this.#figure.examples.clips?.[from];
    const spec = from === null ? { keys: [] } : at ? at.file.file.clips?.[at.name] : example;
    if (!spec) throw new Error(`no clip ${from} in the file, the library or the examples`);
    const names = new Set(Object.values(this.#figure.clips).map((c) => c.name));
    const taken = (name: string) => names.has(name) || !!this.#figure.opened?.file.clips?.[name];
    const poses =
      at && at.file !== this.#figure.opened
        ? this.#figure.motion.takenAlong(
            at.file.file,
            spec.keys.map((k) => k.pose),
          )
        : {};
    const shown = from !== null && this.#figure.clip === from;
    if (from !== null) this.#viewer.setOtherSide(false);
    this.#hooks.record();
    [this.key, this.#keyPose, this.#from] = [null, null, from];
    this.#remake({ name: from === null ? unused(taken, "my_clip") : nameOf(from), clip: spec, poses });
    if (shown && this.made) this.#figure.applyPose(this.madeKey, Math.min(this.#figure.time, this.made.duration));
  }

  endClip() {
    if (this.making) this.#hooks.record();
    [this.key, this.#keyPose] = [null, null];
    this.#remake(null);
  }

  renameClip(name: string) {
    if (!this.making || !isName(name)) return;
    if (name !== this.making.name && this.#figure.opened?.file.clips?.[name]) return;
    this.#hooks.record();
    this.#remake({ ...this.making, name });
  }

  addKey(time: number) {
    const m = this.making;
    if (!m || !Number.isFinite(time)) return;
    this.#hooks.record();
    if (!this.#figure.own.angles) this.#figure.takeOver();
    const kept = this.#keyPose;
    const same =
      kept && this.#figure.own.angles === kept.angles && (this.#ownSpecs(m)[kept.pose] ?? this.#examples[kept.pose])
        ? kept.pose
        : null;
    const name = same ?? this.#poseName(m);
    const key = keyOf(keyTime(time), name, this.#savedHold(), this.#figure.own.reach, this.#figure.props());
    let next = withKey(m, key, same ? undefined : { name, spec: this.#posed() });
    if (!m.clip.keys.length) next = withSetup(next, this.#figure.setup);
    this.#keyPose = { pose: name, angles: this.#figure.own.angles! };
    this.key = next.clip.keys.indexOf(key);
    this.#remake(next);
  }

  removeKey(k: number) {
    const m = this.making;
    if (!m?.clip.keys[k]) return;
    this.#hooks.record();
    this.#keepKey(m, withoutKey(m, k));
  }

  moveKey(k: number, by: -1 | 1) {
    const m = this.making;
    if (!m?.clip.keys[k] || !m.clip.keys[k + by]) return;
    this.#hooks.record();
    this.key = this.key === k ? k + by : this.key === k + by ? k : this.key;
    this.#remake(movedKey(m, k, by));
  }

  setKeyTime(k: number, time: number) {
    const m = this.making;
    const moved = m?.clip.keys[k] && Number.isFinite(time) ? timedKey(m, k, time) : null;
    if (!m || !moved) return;
    this.#hooks.record();
    this.#keepKey(m, moved.making, this.key === k ? moved.index : undefined);
  }

  setKeyPass(k: number, on: boolean) {
    const m = this.making;
    if (!m?.clip.keys[k]) return;
    this.#hooks.record();
    this.#remake(passedKey(m, k, on));
  }

  goToKey(k: number) {
    if (this.#figure.own.angles && this.making?.clip.keys[k]) this.#hooks.record();
    this.#goToKey(k);
  }

  #goToKey(k: number) {
    const m = this.making;
    const key = m?.clip.keys[k];
    if (!m || !key) return;
    let angles: Angles;
    try {
      const spec = based(this.#examples, this.#ownSpecs(m), key.pose);
      angles = spelled(this.#figure.rig, this.#figure.meta, spec, `pose ${key.pose}`);
    } catch {
      return;
    }
    this.key = k;
    this.#viewer.playing = false;
    this.#figure.showSetup(m.clip.setup && this.#figure.setups.has(m.clip.setup) ? m.clip.setup : null);
    const made = this.made;
    if (made) {
      const f = Math.min(frameOf(key.time), made.frames.times.length - 1);
      const [q, root] = [made.frames.rotations[f], made.frames.rootTranslation[f]];
      this.#figure.own.keep(
        angles,
        this.#heldAt(k) ?? null,
        this.#at(made.frames.reach, key.time)?.reach ?? [],
        q,
        root,
      );
    } else {
      this.#figure.own.keep(angles, null, [], null, [0, 0, 0]);
    }
    this.#figure.showUse({ kind: "clip", name: this.madeKey!, time: key.time });
    this.#keyPose = { pose: key.pose, angles: this.#figure.own.angles! };
  }

  putBack() {
    const m = this.making;
    const k = this.key;
    if (!m || k === null || !m.clip.keys[k] || !this.#figure.own.angles) return;
    this.#hooks.record();
    const was = m.clip.keys[k].pose;
    const name = this.#madeFor(m, was) ? was : this.#poseName(m);
    const key = keyOf(0, name, this.#savedHold(), this.#figure.own.reach, this.#figure.props());
    this.#keyPose = { pose: name, angles: this.#figure.own.angles };
    this.#remake(putBack(m, k, name, this.#posed(), key));
  }

  keyReach(k: number): string[] {
    const key = this.making?.clip.keys[k];
    if (!key) return [];
    if (!this.made) return reachOf(key.reach, this.#figure.rig);
    return this.#at(this.made.frames.reach, key.time)?.reach ?? [];
  }

  canKeyReach(k: number, joint: string): boolean {
    const key = this.making?.clip.keys[k];
    if (!key || !this.made) return false;
    try {
      reaching(this.#figure.placer, [joint], this.#heldAt(k), "");
      return true;
    } catch {
      return false;
    }
  }

  setKeyReach(k: number, joint: string, on: boolean) {
    const m = this.making;
    if (!m?.clip.keys[k] || (on && !this.canKeyReach(k, joint))) return;
    const was = this.keyReach(k);
    const now = (on ? [...new Set([...was, joint])] : was.filter((j) => j !== joint)).sort(
      (a, b) => this.#figure.rig.index.get(a)! - this.#figure.rig.index.get(b)!,
    );
    if (now.join() === was.join()) return;
    this.#hooks.record();
    const keys = m.clip.keys.map((key, i) => {
      if (i === k) return { ...key, reach: legsSpec(now) };
      const after = i === k + 1 && key.reach === undefined ? this.keyReach(i) : null;
      return after && after.join() !== now.join() ? { ...key, reach: legsSpec(after) } : key;
    });
    this.#remake({ ...m, clip: { ...m.clip, keys } });
    if (this.key === k) this.#goToKey(k);
  }

  keyLetGo(k: number): string[] {
    const key = this.making?.clip.keys[k];
    return key ? this.#inOrder(lettingGo(key, this.#figure.placer.anchors)) : [];
  }

  keyHeld(k: number): string[] | null {
    const held = this.#heldOf(k);
    return held ? this.#inOrder(Object.keys(held).filter((a) => held[a].kind !== "body")) : null;
  }

  setKeyLetGo(k: number, anchor: string, on: boolean): LetGoRefused | null {
    const m = this.making;
    if (!m?.clip.keys[k]) return null;
    const letting = this.keyLetGo(k);
    if (on === letting.includes(anchor)) return null;
    const no = on ? letGoNo(this.#heldOf(k), k === m.clip.keys.length - 1, anchor) : null;
    if (no) return { no };
    const now = on ? [...letting, anchor] : letting.filter((a) => a !== anchor);
    const next = withLetGo(m, k, now, [...this.#figure.placer.anchors.keys()]);
    const tried = this.#play(next);
    if (on && tried.problem && !this.madeProblem) return { no: "cannot", reason: tried.problem };
    this.#hooks.record();
    this.#remake(next, true, tried);
    if (this.key === k) this.#goToKey(k);
    return null;
  }

  #heldOf(k: number): Hold | undefined {
    return this.made ? (this.#heldAt(k) ?? {}) : undefined;
  }

  #heldAt(k: number): Hold | undefined {
    const key = this.making?.clip.keys[k];
    if (!key || !this.made) return undefined;
    const begun = this.made.frames.holds.filter((h) => h.time <= key.time + 1e-6);
    if (key.letGo) begun.pop();
    return begun.at(-1)?.hold;
  }

  #inOrder(names: string[]): string[] {
    const order = [...this.#figure.placer.anchors.keys()];
    return [...names].sort((a, b) => order.indexOf(a) - order.indexOf(b));
  }

  #at<T extends { time: number }>(list: T[], time: number): T | undefined {
    return list.filter((h) => h.time <= time + 1e-6).at(-1);
  }

  setClipLoop(on: boolean) {
    if (!this.making) return;
    this.#hooks.record();
    this.making = withLoop(this.making, on);
    if (this.made) this.made = { ...this.made, loop: on };
    if (this.#figure.clip === this.madeKey) this.#viewer.loop = on;
  }

  setClipSetup(setup: string | null) {
    const m = this.making;
    if (!m) return;
    if (setup !== null && !this.#figure.setups.has(setup)) throw new Error(`unknown setup ${setup}`);
    this.#hooks.record();
    this.#figure.putOn(setup);
    this.#remake(withSetup(m, setup));
  }

  snapshot(): Pick<Snapshot, "making" | "key" | "keyPose" | "from"> {
    return { making: this.making, key: this.key, keyPose: this.#keyPose, from: this.#from };
  }

  restore(s: Pick<Snapshot, "making" | "key" | "keyPose" | "from">, reshow: boolean) {
    [this.key, this.#keyPose, this.#from] = [s.key, s.keyPose, s.from];
    if (s.making !== this.making) this.#remake(s.making, reshow);
  }

  rebuild(making: Making | null, key: number | null) {
    [this.key, this.#keyPose, this.#from] = [key, null, null];
    this.#remake(making, false);
  }

  replay() {
    this.#remake(this.making, false);
  }

  #play(next: Making | null): { made: (Clip & { frames: Played }) | null; problem: string } {
    if (!next || next.clip.keys.length < 2) return { made: null, problem: "" };
    try {
      const file = this.#figure.opened?.file;
      const setups = {
        ...this.#figure.motion.shelfSetups,
        ...this.#figure.examples.setups,
        ...file?.setups,
      };
      const named = resolved(
        this.#figure.rig,
        this.#figure.meta,
        this.#examples,
        this.#ownSpecs(next),
        setups,
        next.clip.keys.map((key) => key.pose),
      );
      const motion: MotionFile = {
        poses: named,
        clips: { [next.name]: next.clip },
        setups,
        anchors: file?.anchors,
      };
      return { made: played(this.#figure.rig, this.#figure.placer, this.#figure.meta, motion, next.name), problem: "" };
    } catch (problem) {
      return { made: null, problem: (problem as Error).message };
    }
  }

  #remake(next: Making | null, reshow = true, tried = this.#play(next)) {
    const shown = this.#figure.clip !== null && this.#figure.clip === this.madeKey;
    const was = this.making?.name;
    if (shown && next && !next.clip.loop !== !this.making!.clip.loop) this.#viewer.loop = !!next.clip.loop;
    this.making = next;
    [this.made, this.madeProblem] = [tried.made, tried.problem];
    this.#figure.setMade();
    if (!reshow || !shown) return;
    const clips = this.#figure.clips;
    const key = [this.madeKey, FILE + was, this.#from].find((k) => k !== null && k in clips);
    if (key)
      void this.#figure.whenPlaced(key, () =>
        this.#figure.applyPose(key, Math.min(this.#figure.time, clips[key].duration)),
      );
    else this.#viewer.closeClip();
  }

  #keepKey(m: Making, next: Making, index?: number) {
    const chosen = this.key === null ? undefined : m.clip.keys[this.key];
    const at = index ?? next.clip.keys.findIndex((key) => key.time === chosen?.time);
    this.key = at >= 0 ? at : null;
    this.#remake(next);
  }

  get #examples(): Record<string, PoseSpec> {
    return this.#figure.examples.poses ?? {};
  }
  #ownSpecs(m: Making): Record<string, PoseSpec> {
    return { ...this.#figure.opened?.file.poses, ...m.poses };
  }

  #savedHold() {
    return this.#figure.own.holds && this.#figure.placer.describe(this.#figure.own.holds);
  }

  #posed(): PoseSpec {
    return poseOf({ angles: this.#figure.own.angles!, setup: this.#figure.setup, hold: null, reach: [] }, []);
  }

  #poseName(m: Making): string {
    const taken = (name: string) =>
      !!(
        m.poses[name] ??
        this.#figure.opened?.file.poses?.[name] ??
        this.#figure.examples.poses?.[name] ??
        this.#figure.meta.poses[name] ??
        (this.#figure.motion.library.some((s) => !!s.opened && name in s.opened.poses) || undefined)
      );
    return unused(taken, m.name, true);
  }

  #madeFor(m: Making, pose: string): boolean {
    if (m.poses[pose]) return true;
    const file = this.#figure.opened?.file;
    if (!file?.poses?.[pose] || this.#figure.examples.poses?.[pose] || this.#figure.meta.poses[pose]) return false;
    const clips = Object.entries(file.clips ?? {}).filter(([name]) => name !== m.name);
    return !clips.some(([, clip]) => clip.keys.some((key) => key.pose === pose));
  }
}
