import type { Played } from "../engine/keys";
import { unused, withClip } from "../engine/making";
import type { Clip, MotionFile, Pose, PoseSpec, PropSpec } from "../engine/meta";
import { type Baked, type Opened, formatFile, open, resolved, withPose } from "../engine/motionfile";
import { nameOf } from "../debug";
import type { Figure } from "./figure.svelte";
import type { ClipMaker } from "./making.svelte";
import { EXAMPLE, FILE, LIBRARY, MAKING } from "./names";

/** A motion file of the library (tools/viewer-assets.mjs), opened like the examples, or why it cannot be shown. */
export interface Shelf {
  name: string;
  opened: Opened | null;
  problem: string;
  flat?: boolean; // listed among the examples, not as a file of its own
}

/** A motion file of the library as it is read, with the frames of its clips where they lie baked beside it. */
export interface Shelved {
  name: string;
  text: string;
  baked?: (clip: string) => Promise<Baked | null>;
  flat?: boolean;
}

/**
 * The motion files that the index of a library folder names; none without an index. Rejects where one of them cannot be
 * read. `progress` hears the share of them that is there (0 to 1).
 */
export async function readLibrary(folder: string, progress?: (share: number) => void): Promise<Shelved[]> {
  const answer = await fetch(`${folder}index.json`);
  const index = (answer.ok ? await answer.json() : { files: [] }) as {
    files: string[];
    baked?: Record<string, string[]>;
    flat?: boolean;
  };
  let read = 0;
  return Promise.all(
    index.files.map(async (name) => {
      const file = await fetch(folder + encodeURIComponent(name));
      if (!file.ok) throw new Error(`${name} not found (${file.status})`);
      const text = await file.text();
      progress?.(++read / index.files.length);
      const baked = async (clip: string) =>
        index.baked?.[name]?.includes(clip) ? readBaked(`${folder}${name.replace(/\.json$/, "")}/${clip}`) : null;
      return { name, text, baked, flat: index.flat };
    }),
  );
}

/** A clip's compact file, null where it cannot be read: its frames are placed in the page then. */
async function readBaked(path: string): Promise<Baked | null> {
  try {
    const answer = await fetch(`${path}.json.deflate`);
    if (!answer.ok) return null;
    return await new Response(answer.body!.pipeThrough(new DecompressionStream("deflate-raw"))).json();
  } catch {
    return null;
  }
}

/** A group of the lists of poses and clips: the open file, a file of the library or the examples, by key. */
export interface Origin {
  id: string; // "file", "library/<file>" or "examples"
  name: string; // of the file; empty for the examples
  problem: string; // why the file cannot be shown
  poses: string[];
  clips: string[]; // the open file's without the one of the clip being made's name, which saving replaces
  hung: string[]; // its poses whose limbs hang in the pipeline
  mixed?: boolean; // the examples with a library's files among them, listed by the name shown
}

// What the motion files read of their figure: its data, the file open, the setup on stage and the own pose.
type Uses = Pick<
  Figure,
  "body" | "rig" | "meta" | "placer" | "examples" | "opened" | "shelves" | "setup" | "own" | "addSetup"
>;

/** What the viewer the figure is shown in does for the motion files. */
interface Hooks {
  /** The clip being made on the figure (state/making.svelte.ts); none on the other body's. */
  making(): Pick<ClipMaker, "making" | "made" | "madeKey">;
  /** A file opened on the figures and the stage, or none, and what is shown shown anew. */
  open(opened: Opened | null): void;
}

/**
 * The motion files beside the examples: the library (`Figure.shelves`), whose files join after the first picture, and the
 * file opened on top (`Figure.opened`, which the figure puts on its models and the stage). Their poses, clips and setups by
 * key, and opening and saving a file.
 */
export class MotionFiles {
  // what the library adds to the examples, by key; a setup by its name, the first file's where two share one
  #shelved: {
    poses: Record<string, Pose>; // each placed when first read
    clips: Record<string, Clip & { frames: Played }>; // the frames of each placed when it is first played
    setups: Record<string, PropSpec[]>;
  } = { poses: {}, clips: {}, setups: {} };
  #figure: Uses;
  #hooks: Hooks;

  // the same, read so that what shows it follows the files as they join
  get #joined() {
    void this.library;
    return this.#shelved;
  }

  constructor(figure: Uses, hooks: Hooks, library: Shelved[]) {
    this.#figure = figure;
    this.#hooks = hooks;
    for (const file of library) this.shelve(this.read(file));
  }

  /** The library: motion files shown beside the examples, each under its name. */
  get library(): Shelf[] {
    return this.#figure.shelves;
  }

  /** A file of the library opened on top of the examples, or why it cannot be shown. */
  read({ name, text, baked, flat }: Shelved): Shelf {
    try {
      return { name, opened: this.#read(text, name, baked), problem: "", flat };
    } catch (problem) {
      return { name, opened: null, problem: (problem as Error).message };
    }
  }

  /**
   * One file more of the library, after those that are there. Its poses and clips join the examples under their keys (on
   * the figures once placed), its setups the stage where no example or file before it has one of their names.
   */
  shelve(file: Shelf) {
    const { poses = {}, clips = [], setups = {} } = file.opened ?? {};
    const s = this.#shelved;
    const at = `${LIBRARY}${file.name}/`;
    for (const pose of Object.keys(poses)) {
      Object.defineProperty(s.poses, at + pose, { enumerable: true, get: () => poses[pose] }); // placed when read
    }
    for (const clip of clips) s.clips[at + clip.name] = clip; // its frames placed when first played
    for (const [setup, props] of Object.entries(setups)) {
      if (this.#figure.addSetup(setup, props)) s.setups[setup] = props;
    }
    this.#figure.shelves = [...this.#figure.shelves, file];
  }

  /** The poses by key (debug.ts): the metadata's, the library's and the open file's. */
  get poses(): Record<string, Pose> {
    const opened = this.#figure.opened; // read here, so that what reads the poses follows the open file
    return opened || this.library.length
      ? layered(this.#figure.meta.poses, this.#shelved.poses, opened ? prefixed(FILE, opened.poses) : undefined)
      : this.#figure.meta.poses;
  }

  /** The clips by key: the one being made, the open file's, the library's and the metadata's. */
  get clips(): Record<string, Clip> {
    const { made: clip } = this.#hooks.making();
    const made = clip ? { [MAKING + clip.name]: clip } : {};
    const mine = Object.fromEntries((this.#figure.opened?.clips ?? []).map((c) => [FILE + c.name, c]));
    return {
      ...made,
      ...mine,
      ...this.#joined.clips,
      ...Object.fromEntries(this.#figure.meta.clips.map((c) => [c.name, c])),
    };
  }

  /**
   * The lists of poses and clips: the open file's, each library file's and the examples, each by key. What a library file
   * has by an example's name stands in the example's place, and what a flat one has among the examples.
   */
  get origins(): Origin[] {
    const listed = (id: string, name: string, problem: string, file: Opened | null, at: string): Origin => ({
      id,
      name,
      problem,
      poses: Object.keys(file?.poses ?? {})
        .filter((pose) => !file!.file.poses?.[pose].step)
        .map((pose) => at + pose),
      clips: (file?.clips ?? []).map((clip) => at + clip.name),
      hung: Object.keys(file?.hung ?? {}).map((pose) => at + pose),
    });
    const opened = this.#figure.opened && listed("file", this.#figure.opened.name, "", this.#figure.opened, FILE);
    const { making, madeKey } = this.#hooks.making();
    const made = madeKey && FILE + making!.name;
    const shelves = this.library.map((s) =>
      listed(LIBRARY + s.name, s.name, s.problem, s.opened, `${LIBRARY}${s.name}/`),
    );
    const flat = shelves.filter((_, i) => this.library[i].flat);
    const left = (names: string[], kind: "poses" | "clips") => {
      const taken = new Set(shelves.flatMap((shelf) => shelf[kind].map(nameOf)));
      return [...flat.flatMap((shelf) => shelf[kind]), ...names.filter((name) => !taken.has(name))];
    };
    return [
      ...(opened ? [{ ...opened, clips: opened.clips.filter((clip) => clip !== made) }] : []),
      ...shelves.filter((shelf) => !flat.includes(shelf)),
      {
        ...listed("examples", "", "", null, ""),
        ...(flat.length && { mixed: true, hung: flat.flatMap((shelf) => shelf.hung) }),
        poses: left(Object.keys(this.#figure.meta.poses), "poses"),
        clips: left(
          this.#figure.meta.clips.map((c) => c.name),
          "clips",
        ),
      },
    ];
  }

  /** The setups a clip can be put on: the examples', the library's and the open file's. */
  get setupNames(): string[] {
    const { meta, opened } = this.#figure;
    const names = [meta.setups, this.#joined.setups, opened?.setups ?? {}].flatMap(Object.keys);
    return [...new Set(names)];
  }

  /**
   * Open a motion file (JSON in the public form) on top of the examples, in place of the one open before: its poses
   * and clips are shown with them, a name in it replacing the example's. Throws, and changes nothing, where the file
   * or what it asks for cannot be shown.
   */
  openFile(text: string, name: string) {
    this.#hooks.open(this.#read(text, name));
  }

  /** Close the opened file: the examples it replaced come back. */
  closeFile() {
    this.#figure.own.origin = null;
    this.#hooks.open(null);
  }

  /**
   * The opened file with the clip being made and its poses in it, else with the own pose, in the public form: in the
   * place of the file's pose it was taken over from, else as `my_pose` (`my_pose_2`, …). The file stays open with
   * them, so that saving again replaces them. Without either, the file as it is. A clip being made that cannot be
   * played is not saved (`savable`).
   */
  saveFile(): { name: string; text: string } {
    const { making, made } = this.#hooks.making();
    const { own } = this.#figure;
    const file = this.#figure.opened?.file ?? null;
    let saved: MotionFile = file ?? {};
    if (making) {
      if (!made) throw new Error(`clip ${making.name} cannot be played, so it is not saved`);
      saved = withClip(file, making);
    } else if (own.angles) {
      const name = own.origin ?? unused((n) => !!file?.poses?.[n], "my_pose");
      const hold = own.holds && this.#figure.placer.describe(own.holds);
      saved = withPose(
        file,
        name,
        { angles: own.angles, setup: this.#figure.setup, hold, reach: own.reach },
        this.props(),
      );
      own.origin = name;
    }
    if (this.#figure.body !== "male") saved = { body: this.#figure.body, ...saved };
    const fresh = making ? `${making.name}.motion.json` : "my-poses.json";
    const out = { name: this.#figure.opened?.name ?? fresh, text: formatFile(this.#withShelfSetups(saved)) };
    this.openFile(out.text, out.name);
    return out;
  }

  /** Whether "Save file" writes something: the clip being made where it can be played, else an own pose or a file. */
  get savable(): boolean {
    const { making, made } = this.#hooks.making();
    return making ? made !== null : this.#figure.own.angles !== null || this.#figure.opened !== null;
  }

  /**
   * The file a key's pose or clip comes from, the open one or one of the library, and its name there; null for an
   * example or the clip being made.
   */
  fileOf(key: string): { file: Opened; name: string } | null {
    if (key.startsWith(FILE)) return this.#figure.opened && { file: this.#figure.opened, name: key.slice(FILE.length) };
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

  /** The props of a setup, the one on stage unless another is named: the opened file's, else the examples'. */
  props(setup = this.#figure.setup): PropSpec[] {
    if (!setup) return [];
    const { opened, meta } = this.#figure;
    return opened?.setups[setup] ?? meta.setups[setup]?.props ?? this.#shelved.setups[setup] ?? [];
  }

  // A motion file's text opened on top of the examples (engine/motionfile.ts), refused where it cannot be shown.
  #read(text: string, name: string, baked?: Shelved["baked"]): Opened {
    const { rig, placer, meta, examples } = this.#figure;
    return open(rig, placer, meta, examples, this.#parsed(text), name, baked);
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
    const { body } = this.#figure;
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
    const { rig, meta, examples } = this.#figure;
    const setups = { ...this.shelfSetups, ...examples.setups, ...file.setups };
    return resolved(rig, meta, examples.poses ?? {}, file.poses ?? {}, setups, own);
  }

  // `file` with the library's setups its poses and clips stand on, which a file saved would otherwise only name.
  #withShelfSetups(file: MotionFile): MotionFile {
    const named = [...Object.values(file.poses ?? {}), ...Object.values(file.clips ?? {})].map((e) => e.setup);
    const missing = [...new Set(named)].filter(
      (s): s is string => !!s && !file.setups?.[s] && !this.#figure.examples.setups?.[s] && !!this.#shelved.setups[s],
    );
    if (!missing.length) return file;
    const added = Object.fromEntries(missing.map((s) => [s, { props: this.#shelved.setups[s] }]));
    return { ...file, setups: { ...file.setups, ...added } };
  }
}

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
