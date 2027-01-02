import type { Played } from "../engine/keys";
import { unused, withClip } from "../engine/making";
import type { Clip, Meta, MotionFile, Pose, PoseSpec, PropSpec } from "../engine/meta";
import { type Baked, type Opened, formatFile, open, resolved, withPose } from "../engine/motionfile";
import { nameOf } from "../debug";
import type { Figure } from "./figure.svelte";
import type { ClipMaker } from "./making.svelte";
import { EXAMPLE, FILE, LIBRARY, MAKING } from "./names";

export interface Shelf {
  name: string;
  opened: Opened | null;
  problem: string;
  flat?: boolean;
}

export interface Shelved {
  name: string;
  text: string;
  baked?: (clip: string) => Promise<Baked | null>;
  flat?: boolean;
}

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

async function readBaked(path: string): Promise<Baked | null> {
  try {
    const answer = await fetch(`${path}.json.deflate`);
    if (!answer.ok) return null;
    return await new Response(answer.body!.pipeThrough(new DecompressionStream("deflate-raw"))).json();
  } catch {
    return null;
  }
}

export interface Origin {
  id: string;
  name: string;
  problem: string;
  poses: string[];
  clips: string[];
  hung: string[];
  mixed?: boolean;
}

type Uses = Pick<
  Figure,
  "body" | "rig" | "meta" | "placer" | "examples" | "opened" | "shelves" | "setup" | "own" | "addSetup"
>;

interface Hooks {
  making(): Pick<ClipMaker, "making" | "made" | "madeKey">;
  open(opened: Opened | null): void;
}

export class MotionFiles {
  #shelved: {
    poses: Record<string, Pose>;
    clips: Record<string, Clip & { frames: Played }>;
    setups: Record<string, PropSpec[]>;
    anchors: Record<string, Meta["anchors"]>;
  } = { poses: {}, clips: {}, setups: {}, anchors: {} };
  #figure: Uses;
  #hooks: Hooks;

  get #joined() {
    void this.library;
    return this.#shelved;
  }

  constructor(figure: Uses, hooks: Hooks, library: Shelved[]) {
    this.#figure = figure;
    this.#hooks = hooks;
    for (const file of library) this.shelve(this.read(file));
  }

  get library(): Shelf[] {
    return this.#figure.shelves;
  }

  read({ name, text, baked, flat }: Shelved): Shelf {
    try {
      return { name, opened: this.#read(text, name, baked), problem: "", flat };
    } catch (problem) {
      return { name, opened: null, problem: (problem as Error).message };
    }
  }

  shelve(file: Shelf) {
    const { poses = {}, clips = [], setups = {} } = file.opened ?? {};
    const s = this.#shelved;
    const at = `${LIBRARY}${file.name}/`;
    for (const pose of Object.keys(poses)) {
      Object.defineProperty(s.poses, at + pose, { enumerable: true, get: () => poses[pose] });
    }
    for (const clip of clips) s.clips[at + clip.name] = clip;
    for (const [setup, props] of Object.entries(setups)) {
      if (this.#figure.addSetup(setup, props)) [s.setups[setup], s.anchors[setup]] = [props, file.opened!.anchors];
    }
    this.#figure.shelves = [...this.#figure.shelves, file];
  }

  get poses(): Record<string, Pose> {
    const { meta, opened } = this.#figure;
    return layered(meta.poses, this.#joined.poses, opened ? prefixed(FILE, opened.poses) : undefined);
  }

  get clips(): Record<string, Clip> {
    const { made: clip } = this.#hooks.making();
    const made = clip ? { [MAKING + clip.name]: clip } : {};
    const mine = Object.fromEntries((this.#figure.opened?.clips ?? []).map((c) => [FILE + c.name, c]));
    const shipped = Object.fromEntries(this.#figure.meta.clips.map((c) => [c.name, c]));
    return Object.assign(Object.create(null), made, mine, this.#joined.clips, shipped);
  }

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

  get setupNames(): string[] {
    const { meta, opened } = this.#figure;
    const names = [meta.setups, this.#joined.setups, opened?.setups ?? {}].flatMap(Object.keys);
    return [...new Set(names)];
  }

  openFile(text: string, name: string) {
    this.#hooks.open(this.#read(text, name));
  }

  closeFile() {
    this.#figure.own.origin = null;
    this.#hooks.open(null);
  }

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

  get savable(): boolean {
    const { making, made } = this.#hooks.making();
    return making ? made !== null : this.#figure.own.angles !== null || this.#figure.opened !== null;
  }

  fileOf(key: string): { file: Opened; name: string } | null {
    if (key.startsWith(FILE)) return this.#figure.opened && { file: this.#figure.opened, name: key.slice(FILE.length) };
    if (!key.startsWith(LIBRARY)) return null;
    const cut = key.lastIndexOf("/");
    const file = this.library.find((s) => s.name === key.slice(LIBRARY.length, cut))?.opened;
    return file ? { file, name: key.slice(cut + 1) } : null;
  }

  keyOf(kind: "pose" | "clip", ref: string): string {
    if (ref.startsWith(EXAMPLE)) return ref.slice(EXAMPLE.length);
    if (ref.includes("/")) return ref;
    const known: Record<string, unknown> = kind === "pose" ? this.poses : this.clips;
    const shelves = this.library.map((s) => `${LIBRARY}${s.name}/${ref}`);
    return [...(kind === "clip" ? [MAKING + ref] : []), FILE + ref, ref, ...shelves].find((key) => key in known) ?? ref;
  }

  refOf(kind: "pose" | "clip", key: string): string {
    return key.includes("/") || this.keyOf(kind, key) === key ? key : EXAMPLE + key;
  }

  props(setup = this.#figure.setup): PropSpec[] {
    if (!setup) return [];
    const { opened, meta } = this.#figure;
    return opened?.setups[setup] ?? meta.setups[setup]?.props ?? this.#shelved.setups[setup] ?? [];
  }

  get anchors(): Meta["anchors"] {
    const { opened, meta, setup } = this.#figure;
    if (!setup) return meta.anchors;
    return opened?.setups[setup] ? opened.anchors : (this.#shelved.anchors[setup] ?? meta.anchors);
  }

  #read(text: string, name: string, baked?: Shelved["baked"]): Opened {
    const { rig, placer, meta, examples } = this.#figure;
    return open(rig, placer, meta, examples, this.#parsed(text), name, baked);
  }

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

  get shelfSetups(): Record<string, { props: PropSpec[] }> {
    return Object.fromEntries(Object.entries(this.#shelved.setups).map(([name, props]) => [name, { props }]));
  }

  takenAlong(file: MotionFile, names: string[]): Record<string, PoseSpec> {
    const own = names.filter((name) => file.poses?.[name]);
    const { rig, meta, examples } = this.#figure;
    const setups = { ...this.shelfSetups, ...examples.setups, ...file.setups };
    return resolved(rig, meta, examples.poses ?? {}, file.poses ?? {}, setups, own);
  }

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
