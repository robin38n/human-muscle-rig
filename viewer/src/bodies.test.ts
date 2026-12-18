import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { type Body, bodiesIn, changeBody, startBody, viewBeside, viewFor, viewHandedOver } from "./bodies";
import type { DebugState } from "./debug";

const MALE: Body = { id: "male", metadata: "human-muscle-rig.json" };
const FEMALE: Body = { id: "female", metadata: "human-muscle-rig.female.json" };

function storage(): Storage {
  const kept = new Map<string, string>();
  return {
    getItem: (key: string) => kept.get(key) ?? null,
    setItem: (key: string, value: string) => void kept.set(key, value),
    removeItem: (key: string) => void kept.delete(key),
    clear: () => kept.clear(),
    key: () => null,
    get length() {
      return kept.size;
    },
  };
}

const answer = (ok: boolean, body: unknown) => vi.fn(async () => ({ ok, json: async () => body }) as Response);

beforeEach(() => {
  vi.stubGlobal("localStorage", storage());
  vi.stubGlobal("sessionStorage", storage());
  vi.stubGlobal("location", { href: "http://localhost:8080/?body=male&glb=x.glb&ui=1" });
});
afterEach(() => vi.unstubAllGlobals());

describe("bodies", () => {
  it("are those the list in the folder of the models names, else the male one alone", async () => {
    vi.stubGlobal("fetch", answer(true, { bodies: [MALE, FEMALE] }));
    expect(await bodiesIn("./model/")).toEqual([MALE, FEMALE]);
    vi.stubGlobal("fetch", answer(false, null));
    expect(await bodiesIn("./model/")).toEqual([MALE]);
  });

  it("start on the one the URL names, else the one chosen last, else the first", () => {
    const both = [MALE, FEMALE];
    expect(startBody(both, "")).toBe(MALE);
    expect(startBody(both, "?body=female")).toBe(FEMALE);
    localStorage.setItem("hmr.body", "female");
    expect(startBody(both, "")).toBe(FEMALE);
    expect(startBody(both, "?body=male")).toBe(MALE);
    expect(startBody([MALE], "?body=female")).toBe(MALE); // not built
  });

  it("take along of a view what another body can show", () => {
    const left = { about: "a state", theme: "dark", scene: { floor: "off" }, marks: [{}], file: {}, making: null };
    Object.assign(left, { compareBodies: true }); // the comparison of the sexes is the body's own
    const view = { ...left, mode: "xray", angles: { neck: { flexion: 3 } }, setup: "gym" };
    const of = (more: object) => viewFor({ ...view, ...more } as unknown as DebugState);
    const kept = { mode: "xray", angles: view.angles, setup: "gym" };
    expect(of({ pose: "plank", clip: null })).toEqual({ ...kept, pose: "plank", clip: null });
    const shelved = { pose: null, clip: { name: "library/levers.json/lift", time: 1 } };
    expect(of(shelved)).toEqual({ ...kept, ...shelved });
    // a pose of the open file or of the clip being made: by its angles, without the equipment it was written for
    const own = { mode: "xray", angles: view.angles, setup: null, pose: null, clip: null };
    expect(of({ pose: "file/mine", clip: null })).toEqual(own);
    expect(of({ pose: null, clip: { name: "making/new", time: 0 } })).toEqual(own);
    expect(of({ pose: null, clip: null, useFrom: { kind: "pose", name: "file/mine" } }).useFrom).toBeNull();
    // beside it in the comparison: in this theme and scene, a pose of the open file by its key, which the other lacks
    const beside = viewBeside({ ...view, pose: "file/mine", clip: null } as unknown as DebugState);
    expect(beside).toEqual({ ...kept, theme: "dark", scene: { floor: "off" }, pose: "file/mine", clip: null });
  });

  it("hand the view over once, at a URL that names no body", () => {
    const go = vi.fn();
    const view = { pose: "plank", marks: [{ structure: "femur_r" }] } as unknown as DebugState;
    changeBody("female", view, go);
    expect(go).toHaveBeenCalledWith("http://localhost:8080/?ui=1");
    expect(localStorage.getItem("hmr.body")).toBe("female");
    expect(viewHandedOver()).toEqual({ pose: "plank" });
    expect(viewHandedOver()).toBeNull();
  });

  it("change by the URL where storage is blocked", () => {
    const blocked = { ...storage(), setItem: () => { throw new Error("blocked"); } }; // prettier-ignore
    vi.stubGlobal("sessionStorage", blocked);
    const go = vi.fn();
    changeBody("female", {} as DebugState, go);
    expect(go).toHaveBeenCalledWith("http://localhost:8080/?ui=1&body=female");
  });
});
