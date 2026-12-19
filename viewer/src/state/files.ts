import type { Played } from "../engine/keys";
import { withClip } from "../engine/making";
import type { Clip, MotionFile, Pose, PoseSpec, PropSpec } from "../engine/meta";
import { type Opened, formatFile, freeName, open, resolved, withPose } from "../engine/motionfile";
import type { Figure } from "./figure.svelte";
import type { ClipMaker } from "./making.svelte";
import { EXAMPLE, FILE, LIBRARY, MAKING } from "./names";
import type { OwnPose } from "./own.svelte";

/** A motion file of the library (tools/viewer-assets.mjs), opened like the examples, or why it cannot be shown. */
export interface Shelf {
  name: string;
  opened: Opened | null;
  problem: string;
}

/** A group of the lists of poses and clips: the open file, a file of the library or the examples, by key. */
export interface Origin {
  id: string; // "file", "library/<file>" or "examples"
  name: string; // of the file; empty for the examples
  problem: string; // why the file cannot be shown
  poses: string[];
  clips: string[]; // the open file's without the one of the clip being made's name, which saving replaces
  hung: string[]; // its poses whose limbs hang in the pipeline
}

// What the motion files read of their figure, the clip being made and the own pose.
type Uses = Pick<Figure, "body" | "rig" | "meta" | "placer" | "opened" | "setup"> &
  Pick<ClipMaker, "making" | "made" | "madeKey"> &
  Pick<OwnPose, "angles" | "holds" | "reach">;

/** What the motion files call on their figure. */
interface Calls {
  /** The examples as a motion file (`meta.files.motion`): what an opened file builds on. */
  readonly examples: MotionFile;
  readonly own: OwnPose;
  /** A file opened on the figures and the stage, or none, and what is shown shown anew. */
  open(opened: Opened | null): void;
  /** A setup of the library on stage, where no example or file before it has its name; false where one has. */
  addSetup(name: string, props: PropSpec[]): boolean;
}

/**
 * The motion files beside the examples: the library, each file read when the viewer starts, and the file opened on top
 * (`Figure.opened`, which the figure puts on its models and the stage). Their poses, clips and setups by key, and
 * opening and saving a file.
 */
export class MotionFiles {
  /** The library: motion files shown beside the examples, each under its name. */
  readonly library: Shelf[];
  // what the library adds to the examples, by key; a setup by its name, the first file's where two share one
  #shelved: {
    poses: Record<string, Pose>; // each placed when first read
    clips: Record<string, Clip & { frames: Played }>; // the frames of each placed when it is first played
    setups: Record<string, PropSpec[]>;
  } = { poses: {}, clips: {}, setups: {} };
  #uses: Uses;
  #calls: Calls;

  /** `library`: its motion files, by name, as text. */
  constructor(uses: Uses, calls: Calls, library: { name: string; text: string }[]) {
    this.#uses = uses;
    this.#calls = calls;
    this.library = library.map(({ name, text }) => this.#shelve(name, text));
  }

  /** The poses by key (debug.ts): the metadata's, the library's and the open file's. */
  get poses(): Record<string, Pose> {
    const opened = this.#uses.opened; // read here, so that what reads the poses follows the open file
    return opened || this.library.length
      ? layered(this.#uses.meta.poses, this.#shelved.poses, opened ? prefixed(FILE, opened.poses) : undefined)
      : this.#uses.meta.poses;
  }

  /** The clips by key: the one being made, the open file's, the library's and the metadata's. */
  get clips(): Record<string, Clip> {
    const made = this.#uses.made ? { [MAKING + this.#uses.made.name]: this.#uses.made } : {};
    const mine = Object.fromEntries((this.#uses.opened?.clips ?? []).map((c) => [FILE + c.name, c]));
    return {
      ...made,
      ...mine,
      ...this.#shelved.clips,
      ...Object.fromEntries(this.#uses.meta.clips.map((c) => [c.name, c])),
    };
  }

  /** The lists of poses and clips: the open file's, each library file's and the examples, each by key. */
  get origins(): Origin[] {
    const listed = (id: string, name: string, problem: string, file: Opened | null, at: string): Origin => ({
      id,
      name,
      problem,
      poses: Object.keys(file?.poses ?? {}).map((pose) => at + pose),
      clips: (file?.clips ?? []).map((clip) => at + clip.name),
      hung: Object.keys(file?.hung ?? {}).map((pose) => at + pose),
    });
    const opened = this.#uses.opened && listed("file", this.#uses.opened.name, "", this.#uses.opened, FILE);
    const made = this.#uses.madeKey && FILE + this.#uses.making!.name;
    return [
      ...(opened ? [{ ...opened, clips: opened.clips.filter((clip) => clip !== made) }] : []),
      ...this.library.map((s) => listed(LIBRARY + s.name, s.name, s.problem, s.opened, `${LIBRARY}${s.name}/`)),
      {
        ...listed("examples", "", "", null, ""),
        poses: Object.keys(this.#uses.meta.poses),
        clips: this.#uses.meta.clips.map((c) => c.name),
      },
    ];
  }

  /** The setups a clip can be put on: the examples', the library's and the open file's. */
  get setupNames(): string[] {
    const names = [this.#uses.meta.setups, this.#shelved.setups, this.#uses.opened?.setups ?? {}].flatMap(Object.keys);
    return [...new Set(names)];
  }

  /**
   * Open a motion file (JSON in the public form) on top of the examples, in place of the one open before: its poses
   * and clips are shown with them, a name in it replacing the example's. Throws, and changes nothing, where the file
   * or what it asks for cannot be shown.
   */
  openFile(text: string, name: string) {
    this.#calls.open(
      open(this.#uses.rig, this.#uses.placer, this.#uses.meta, this.#calls.examples, this.#parsed(text), name),
    );
  }

  /** Close the opened file: the examples it replaced come back. */
  closeFile() {
    this.#calls.own.origin = null;
    this.#calls.open(null);
  }

  /**
   * The opened file with the clip being made and its poses in it, else with the own pose, in the public form: in the
   * place of the file's pose it was taken over from, else as `my_pose` (`my_pose_2`, …). The file stays open with
   * them, so that saving again replaces them. Without either, the file as it is. A clip being made that cannot be
   * played is not saved (`savable`).
   */
  saveFile(): { name: string; text: string } {
    const file = this.#uses.opened?.file ?? null;
    let saved: MotionFile = file ?? {};
    if (this.#uses.making) {
      if (!this.#uses.made) throw new Error(`clip ${this.#uses.making.name} cannot be played, so it is not saved`);
      saved = withClip(file, this.#uses.making);
    } else if (this.#uses.angles) {
      const name = this.#calls.own.origin ?? freeName(file);
      const hold = this.#uses.holds && this.#uses.placer.describe(this.#uses.holds);
      saved = withPose(
        file,
        name,
        { angles: this.#uses.angles, setup: this.#uses.setup, hold, reach: this.#uses.reach },
        this.props(),
      );
      this.#calls.own.origin = name;
    }
    if (this.#uses.body !== "male") saved = { body: this.#uses.body, ...saved };
    const fresh = this.#uses.making ? `${this.#uses.making.name}.motion.json` : "my-poses.json";
    const out = { name: this.#uses.opened?.name ?? fresh, text: formatFile(this.#withShelfSetups(saved)) };
    this.openFile(out.text, out.name);
    return out;
  }

  /** Whether "Save file" writes something: the clip being made where it can be played, else an own pose or a file. */
  get savable(): boolean {
    return this.#uses.making ? this.#uses.made !== null : this.#uses.angles !== null || this.#uses.opened !== null;
  }

  /**
   * The file a key's pose or clip comes from, the open one or one of the library, and its name there; null for an
   * example or the clip being made.
   */
  fileOf(key: string): { file: Opened; name: string } | null {
    if (key.startsWith(FILE)) return this.#uses.opened && { file: this.#uses.opened, name: key.slice(FILE.length) };
    if (!key.startsWith(LIBRARY)) return null;
    const cut = key.lastIndexOf("/");
    const file = this.library.find((s) => s.name === key.slice(LIBRARY.length, cut))?.opened;
    return file ? { file, name: key.slice(cut + 1) } : null;
  }

  /**
   * The key of a pose or clip as a state or `hmr.setPose` names it: a key, `examples/<name>`, or a name alone as
   * before keys, the clip being made's, else the open file's, the example's or the first library file's. One that
   * names none is given back, for the caller to refuse.
   */
  keyOf(kind: "pose" | "clip", ref: string): string {
    if (ref.startsWith(EXAMPLE)) return ref.slice(EXAMPLE.length);
    if (ref.includes("/")) return ref;
    const known: Record<string, unknown> = kind === "pose" ? this.poses : this.clips;
    const shelves = this.library.map((s) => `${LIBRARY}${s.name}/${ref}`);
    return [...(kind === "clip" ? [MAKING + ref] : []), FILE + ref, ref, ...shelves].find((key) => key in known) ?? ref;
  }

  /** A key as a state writes it: an example as `examples/<name>` where its name alone would mean another. */
  refOf(kind: "pose" | "clip", key: string): string {
    return key.includes("/") || this.keyOf(kind, key) === key ? key : EXAMPLE + key;
  }

  /** The props of the setup on stage: the opened file's, else the examples'. */
  props(): PropSpec[] {
    if (!this.#uses.setup) return [];
    return (
      this.#uses.opened?.setups[this.#uses.setup] ??
      this.#uses.meta.setups[this.#uses.setup]?.props ??
      this.#shelved.setups[this.#uses.setup] ??
      []
    );
  }

  // A file of the library opened on top of the examples, or why it cannot be shown. Its poses and clips join the
  // examples under their keys (on the figures once placed), its setups the stage where no example or file before it
  // has one of their names.
  #shelve(name: string, text: string): Shelf {
    let opened: Opened;
    try {
      opened = open(this.#uses.rig, this.#uses.placer, this.#uses.meta, this.#calls.examples, this.#parsed(text), name);
    } catch (problem) {
      return { name, opened: null, problem: (problem as Error).message };
    }
    const s = this.#shelved;
    const at = `${LIBRARY}${name}/`;
    for (const pose of Object.keys(opened.poses)) {
      Object.defineProperty(s.poses, at + pose, { enumerable: true, get: () => opened.poses[pose] }); // placed when read
    }
    for (const clip of opened.clips) s.clips[at + clip.name] = clip; // its frames placed when first played
    for (const [setup, props] of Object.entries(opened.setups)) {
      if (this.#calls.addSetup(setup, props)) s.setups[setup] = props;
    }
    return { name, opened, problem: "" };
  }

  // The text of a motion file as data, refused where it is not written on the body shown: its lengths and angles are the
  // other one's, and its hands and feet would miss what holds them.
  #parsed(text: string): unknown {
    let data: MotionFile | null;
    try {
      data = JSON.parse(text);
    } catch (problem) {
      throw new Error(`not JSON: ${(problem as Error).message}`);
    }
    const { body } = this.#uses;
    const on = data?.body ?? "male";
    if (on !== body) throw new Error(`written on the ${on} body, shown is the ${body} one`);
    return data;
  }

  /** The library's setups as a motion file writes them. */
  get shelfSetups(): Record<string, { props: PropSpec[] }> {
    return Object.fromEntries(Object.entries(this.#shelved.setups).map(([name, props]) => [name, { props }]));
  }

  /**
   * The poses `names` of a file of the library, as a clip made from one of its clips takes them along: `base`
   * filled in, every joint by its own name. Those it does not have are the examples'.
   */
  takenAlong(file: MotionFile, names: string[]): Record<string, PoseSpec> {
    const own = names.filter((name) => file.poses?.[name]); // the file's, where it names an example's too
    const setups = { ...this.shelfSetups, ...this.#calls.examples.setups, ...file.setups };
    return resolved(this.#uses.rig, this.#uses.meta, { ...this.#calls.examples.poses, ...file.poses }, setups, own);
  }

  // `file` with the library's setups its poses and clips stand on, which a file saved would otherwise only name.
  #withShelfSetups(file: MotionFile): MotionFile {
    const named = [...Object.values(file.poses ?? {}), ...Object.values(file.clips ?? {})].map((e) => e.setup);
    const missing = [...new Set(named)].filter(
      (s): s is string => !!s && !file.setups?.[s] && !this.#calls.examples.setups?.[s] && !!this.#shelved.setups[s],
    );
    if (!missing.length) return file;
    const added = Object.fromEntries(missing.map((s) => [s, { props: this.#shelved.setups[s] }]));
    return { ...file, setups: { ...file.setups, ...added } };
  }
}

// A motion file's text as JSON, or what keeps it from being read.
// A record under keys with `prefix` before each name, reading only what is asked for.
function prefixed<T>(prefix: string, record: Record<string, T>): Record<string, T> {
  const name = (key: string | symbol) =>
    typeof key === "string" && key.startsWith(prefix) && Object.hasOwn(record, key.slice(prefix.length))
      ? key.slice(prefix.length)
      : null;
  return new Proxy({} as Record<string, T>, {
    get: (_, key) => {
      const n = name(key);
      return n === null ? undefined : record[n];
    },
    has: (_, key) => name(key) !== null,
    ownKeys: () => Object.keys(record).map((n) => prefix + n),
    getOwnPropertyDescriptor: (_, key) => {
      const n = name(key);
      return n === null ? undefined : { enumerable: true, configurable: true, get: () => record[n] };
    },
  });
}

// Records read as one, a later one's name in place of an earlier one's, reading only what is asked for: the poses of
// the library and the open file are placed when first read.
function layered<T>(...records: (Record<string, T> | undefined)[]): Record<string, T> {
  const holder = (name: string | symbol) => {
    if (typeof name !== "string") return undefined;
    for (let i = records.length - 1; i >= 0; i--) if (records[i] && Object.hasOwn(records[i]!, name)) return records[i];
    return undefined;
  };
  return new Proxy({} as Record<string, T>, {
    get: (_, name) => holder(name)?.[name as string],
    has: (_, name) => holder(name) !== undefined,
    ownKeys: () => [...new Set(records.flatMap((r) => (r ? Object.keys(r) : [])))],
    getOwnPropertyDescriptor: (_, name) => {
      const r = holder(name);
      return r && { enumerable: true, configurable: true, get: () => r[name as string] };
    },
  });
}
