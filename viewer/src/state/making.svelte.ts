import { nameOf } from "../debug";
import { FPS, type Played, reachOf, reaching } from "../engine/keys";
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
import { based, legsSpec, played, poseOf, resolved, spelled } from "../engine/motionfile";
import type { Angles } from "../engine/rig";
import { fold } from "../selection";
import type { Viewer } from "../state.svelte";
import type { Figure } from "./figure.svelte";
import { FILE, MAKING } from "./names";
import type { Snapshot } from "./undo";

/** A name typed for a clip as `renameClip` takes it; empty where nothing of it can be one. */
export const clipName = (typed: string) =>
  fold(typed)
    .trim()
    .replace(/[^a-z0-9_]+/g, "_")
    .replace(/^[^a-z]+/, "");

// What the clip maker sets of the Viewer its figure is shown in: the clip shown, and its side.
type Uses = Pick<Viewer, "playing" | "loop" | "closeClip" | "setOtherSide">;

/** What the Viewer does for the clip maker: keeps what an edit is about to change. */
export interface MakerHooks {
  /** Keep what an edit is about to change, for undo; edits of one `kind` in a run are one step (state/undo.ts). */
  record(kind?: string | null): void;
}

/**
 * The clip made in the viewer (engine/making.ts): own poses as its keys, played as the runtime plays a clip, saved into
 * the open file. The figure shows it and holds the own pose a key goes to or comes from.
 */
export class ClipMaker {
  /** The clip being made (engine/making.ts), saved into the open file; the file's clip of its name gives way to it. */
  making = $state.raw<Making | null>(null);
  /** The clip being made as `playClip` plays it; null where it has fewer than two keys or cannot be played. */
  made = $state.raw<(Clip & { frames: Played }) | null>(null);
  /** Why the clip being made cannot be played (the runtime's message); empty where it can. */
  madeProblem = $state("");
  /** The chosen key of the clip being made, by index: "Put back" puts the own pose into it. */
  key = $state<number | null>(null);
  #keyPose: { pose: string; angles: Angles } | null = null; // the own pose as a key's pose was taken over
  #from: string | null = null; // the clip the clip being made was started from, by key
  #viewer: Uses;
  #figure: Figure;
  #hooks: MakerHooks;

  constructor(viewer: Uses, figure: Figure, hooks: MakerHooks) {
    this.#viewer = viewer;
    this.#figure = figure;
    this.#hooks = hooks;
  }

  /** The key of the clip being made. */
  get madeKey(): string | null {
    return this.making && MAKING + this.making.name;
  }

  /**
   * Start making a clip: a new one (`my_clip`, `my_clip_2`, …) without keys, or a clip of the open file, the library
   * or the examples by key, with its keys, shown on as made where it was shown. The one made before is dropped.
   */
  makeClip(from: string | null = null) {
    const at = from === null ? null : this.#figure.motion.fileOf(from);
    const example = from === null || from.includes("/") ? undefined : this.#figure.examples.clips?.[from];
    const spec = from === null ? { keys: [] } : at ? at.file.file.clips?.[at.name] : example;
    if (!spec) throw new Error(`no clip ${from} in the file, the library or the examples`);
    const names = new Set(Object.values(this.#figure.clips).map((c) => c.name));
    const taken = (name: string) => names.has(name) || !!this.#figure.opened?.file.clips?.[name];
    // a clip of the library takes its poses along: the file it is saved into does not have them
    const poses =
      at && at.file !== this.#figure.opened
        ? this.#figure.motion.takenAlong(
            at.file.file,
            spec.keys.map((k) => k.pose),
          )
        : {};
    const shown = from !== null && this.#figure.clip === from;
    if (from !== null) this.#viewer.setOtherSide(false); // its keys and what they hold are those of the side written
    this.#hooks.record();
    [this.key, this.#keyPose, this.#from] = [null, null, from];
    this.#remake({ name: from === null ? unused(taken, "my_clip") : nameOf(from), clip: spec, poses });
    if (shown && this.made) this.#figure.applyPose(this.madeKey, Math.min(this.#figure.time, this.made.duration));
  }

  /**
   * Stop making the clip: what was not saved is gone; where it was shown, the open file's clip of its name is, else
   * the clip it was started from.
   */
  endClip() {
    if (this.making) this.#hooks.record(); // what was not saved comes back with undo
    [this.key, this.#keyPose] = [null, null];
    this.#remake(null);
  }

  /**
   * The clip being made under another name: lowercase letters, digits and _, from a letter on; not that of another
   * clip of the open file, which saving would replace.
   */
  renameClip(name: string) {
    if (!this.making || !/^[a-z][a-z0-9_]*$/.test(name)) return;
    if (name !== this.making.name && this.#figure.opened?.file.clips?.[name]) return;
    this.#hooks.record();
    this.#remake({ ...this.making, name });
  }

  /**
   * Add the own pose, or else what is shown taken over as one, to the clip being made as a key at `time` (to 0.01 s;
   * a key at that time is replaced), with the hold it keeps (pins included) and its legs that reach. Its pose is made
   * for the clip and named after it (`<clip>_1`, …); one taken over from a key and not changed keeps that key's.
   * The first key puts the clip on the equipment on stage.
   */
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

  /** Remove key `k` of the clip being made, and the pose made for it where no other key names it. */
  removeKey(k: number) {
    const m = this.making;
    if (!m?.clip.keys[k]) return;
    this.#hooks.record();
    this.#keepKey(m, withoutKey(m, k));
  }

  /** Move key `k` one place earlier (-1) or later (1): it changes places with its neighbour, the times stay. */
  moveKey(k: number, by: -1 | 1) {
    const m = this.making;
    if (!m?.clip.keys[k] || !m.clip.keys[k + by]) return;
    this.#hooks.record();
    this.key = this.key === k ? k + by : this.key === k + by ? k : this.key;
    this.#remake(movedKey(m, k, by));
  }

  /** Key `k` at another time (to 0.01 s), in its place in time; refused where another key is at that time. */
  setKeyTime(k: number, time: number) {
    const m = this.making;
    const moved = m?.clip.keys[k] && Number.isFinite(time) ? timedKey(m, k, time) : null;
    if (!m || !moved) return;
    this.#hooks.record();
    this.#keepKey(m, moved.making, this.key === k ? moved.index : undefined);
  }

  /** Key `k` passed: the motion flows through it instead of stopping (not the first or last key). */
  setKeyPass(k: number, on: boolean) {
    const m = this.making;
    if (!m?.clip.keys[k]) return;
    this.#hooks.record();
    this.#remake(passedKey(m, k, on));
  }

  /**
   * Go to key `k` of the clip being made: its pose as the own pose, as written, kept by the key's hold and legs that
   * reach where the clip has them at its time (pins and the feet of the legs where they are in its frame). Where the
   * clip cannot be played, the pose stands on the floor.
   */
  goToKey(k: number) {
    if (this.#figure.own.angles && this.making?.clip.keys[k]) this.#hooks.record(); // the own pose it takes the place of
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
      return; // the problem line names it
    }
    this.key = k;
    this.#viewer.playing = false;
    this.#figure.showSetup(m.clip.setup && this.#figure.setups.has(m.clip.setup) ? m.clip.setup : null);
    const made = this.made;
    if (made) {
      const f = Math.min(Math.round(key.time * FPS), made.frames.times.length - 1);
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

  /**
   * Put the own pose into the chosen key, with the hold it keeps and its legs that reach; its time and pass stay. The
   * key's pose is changed where it is the clip's own (made for it, or the file's and named by no other clip), for
   * every key that names it; else the key gets a pose made for it.
   */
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

  /** The limbs that reach at key `k` of the clip being made (thigh and upper arm joints), as the clip has them there. */
  keyReach(k: number): string[] {
    const key = this.making?.clip.keys[k];
    if (!key) return [];
    if (!this.made) return reachOf(key.reach, this.#figure.rig);
    return this.#at(this.made.frames.reach, key.time)?.reach ?? [];
  }

  /** Whether the limb of `joint` can reach at key `k`: the clip holds its place there (one anchor of a hand, heel and ball). */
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

  /**
   * Key `k` with the limb of `joint` reaching or not, as its own `reach` (it applies from the key on: the next key
   * keeps what it had where it would otherwise take the change). The own pose follows where the key is chosen.
   */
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

  /** The anchors key `k` of the clip being made lets go of, each by its own name, in the order of the metadata. */
  keyLetGo(k: number): string[] {
    const key = this.making?.clip.keys[k];
    return key ? this.#inOrder(lettingGo(key, this.#figure.placer.anchors)) : [];
  }

  /**
   * The anchors key `k` holds on something before it lets go of any (the place of the body that a hold names moves
   * nothing and is left out), in the order of the metadata; null where the clip cannot be played, so the hold is not known.
   */
  keyHeld(k: number): string[] | null {
    const held = this.#heldOf(k);
    return held ? this.#inOrder(Object.keys(held).filter((a) => held[a].kind !== "body")) : null;
  }

  /**
   * Key `k` of the clip being made letting go of `anchor` or not; it applies from the key's frame on. Where the key
   * cannot let go of it (`letGoNo`), or the clip that played before cannot be played with it let go (the runtime's
   * reason is given), that is answered and nothing changes. The own pose follows where the key is chosen.
   */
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

  // What key `k` holds before it lets go of anything: none (an empty hold) where the clip holds nothing there, undefined
  // where the clip is not played.
  #heldOf(k: number): Hold | undefined {
    return this.made ? (this.#heldAt(k) ?? {}) : undefined;
  }

  // The hold at key `k` before the key lets go of anything (undefined where the clip is not played or has none): the
  // last entry of the clip's holds at the key's time, but the key's own letting go, which comes after.
  #heldAt(k: number): Hold | undefined {
    const key = this.making?.clip.keys[k];
    if (!key || !this.made) return undefined;
    const begun = this.made.frames.holds.filter((h) => h.time <= key.time + 1e-6);
    if (key.letGo) begun.pop();
    return begun.at(-1)?.hold;
  }

  // `names` in the order of the metadata's anchors.
  #inOrder(names: string[]): string[] {
    const order = [...this.#figure.placer.anchors.keys()];
    return [...names].sort((a, b) => order.indexOf(a) - order.indexOf(b));
  }

  // The last of a timeline (`holds`, `reach`) that has begun by `time`.
  #at<T extends { time: number }>(list: T[], time: number): T | undefined {
    return list.filter((h) => h.time <= time + 1e-6).at(-1);
  }

  /** Whether the clip being made loops; its frames stay as they are. */
  setClipLoop(on: boolean) {
    if (!this.making) return;
    this.#hooks.record();
    this.making = withLoop(this.making, on);
    if (this.made) this.made = { ...this.made, loop: on };
    if (this.#figure.clip === this.madeKey) this.#viewer.loop = on;
  }

  /**
   * The clip being made, and the poses made for it, on the equipment of a setup or none (null). An own pose goes
   * with it and lets go of what it held on props that are gone.
   */
  setClipSetup(setup: string | null) {
    const m = this.making;
    if (!m) return;
    if (setup !== null && !this.#figure.setups.has(setup)) throw new Error(`unknown setup ${setup}`);
    this.#hooks.record();
    this.#figure.putOn(setup);
    this.#remake(withSetup(m, setup));
  }

  /** What undo keeps of the clip maker (state/undo.ts). */
  snapshot(): Pick<Snapshot, "making" | "key" | "keyPose" | "from"> {
    return { making: this.making, key: this.key, keyPose: this.#keyPose, from: this.#from };
  }

  /** Back to what undo kept: the clip played anew where it is another one, and shown anew with `reshow`. */
  restore(s: Pick<Snapshot, "making" | "key" | "keyPose" | "from">, reshow: boolean) {
    [this.key, this.#keyPose, this.#from] = [s.key, s.keyPose, s.from];
    if (s.making !== this.making) this.#remake(s.making, reshow);
  }

  /** The clip of a state, or none, with its chosen key; what is shown stays. */
  rebuild(making: Making | null, key: number | null) {
    [this.key, this.#keyPose, this.#from] = [key, null, null];
    this.#remake(making, false);
  }

  /** The clip being made played anew on what the files give now (a file opened or closed); what is shown stays. */
  replay() {
    this.#remake(this.making, false);
  }

  // `next` played as the runtime plays a clip: its frames, or why it cannot be (empty where it has fewer than two keys).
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

  // The clip being made set to `next` and played anew (`made`, or why not: `madeProblem`), on both figures; shown
  // anew where it was shown (with `reshow`).
  #remake(next: Making | null, reshow = true, tried = this.#play(next)) {
    const shown = this.#figure.clip !== null && this.#figure.clip === this.madeKey;
    const was = this.making?.name;
    if (shown && next && !next.clip.loop !== !this.making!.clip.loop) this.#viewer.loop = !!next.clip.loop;
    this.making = next;
    [this.made, this.madeProblem] = [tried.made, tried.problem];
    this.#figure.setMade();
    if (!reshow || !shown) return;
    // the clip made, else the open file's of its name, else the one it was started from
    const clips = this.#figure.clips;
    const key = [this.madeKey, FILE + was, this.#from].find((k) => k !== null && k in clips);
    if (key)
      void this.#figure.whenPlaced(key, () =>
        this.#figure.applyPose(key, Math.min(this.#figure.time, clips[key].duration)),
      );
    else this.#viewer.closeClip();
  }

  // `next` for the clip being made, the chosen key followed to its place (`index`, else the same key), or none.
  #keepKey(m: Making, next: Making, index?: number) {
    const chosen = this.key === null ? undefined : m.clip.keys[this.key];
    const at = index ?? (chosen ? next.clip.keys.indexOf(chosen) : -1);
    this.key = at >= 0 ? at : null;
    this.#remake(next);
  }

  // The poses a key of the clip being made may name: the examples', and in their place the open file's and those made
  // for it.
  get #examples(): Record<string, PoseSpec> {
    return this.#figure.examples.poses ?? {};
  }
  #ownSpecs(m: Making): Record<string, PoseSpec> {
    return { ...this.#figure.opened?.file.poses, ...m.poses };
  }

  // The own pose's hold as the debug state keeps it, null without.
  #savedHold() {
    return this.#figure.own.holds && this.#figure.placer.describe(this.#figure.own.holds);
  }

  // The own pose as a pose made for a clip: its angles on its setup; its hold and legs that reach go on the key.
  #posed(): PoseSpec {
    return poseOf({ angles: this.#figure.own.angles!, setup: this.#figure.setup, hold: null, reach: [] }, []);
  }

  // A name for a pose made for the clip: `<clip>_1`, … that no pose of the examples, the file or the clip has.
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

  // Whether a pose of the clip being made is its own to change: made for it, or the file's, no example's and named by
  // no other clip of the file.
  #madeFor(m: Making, pose: string): boolean {
    if (m.poses[pose]) return true;
    const file = this.#figure.opened?.file;
    if (!file?.poses?.[pose] || this.#figure.examples.poses?.[pose] || this.#figure.meta.poses[pose]) return false;
    const clips = Object.entries(file.clips ?? {}).filter(([name]) => name !== m.name);
    return !clips.some(([, clip]) => clip.keys.some((key) => key.pose === pose));
  }
}
