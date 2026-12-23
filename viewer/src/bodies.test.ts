import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { type Body, bodiesIn, rememberBody, startBody } from "./bodies";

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
  vi.stubGlobal("history", { state: null, replaceState: vi.fn() });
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

  it("start on the one shown last, which the page's URL no longer overrules", () => {
    const at = (href: string) => vi.stubGlobal("location", { href });
    const both = [MALE, FEMALE];
    at("http://localhost:8080/?body=male&glb=x.glb&ui=1");
    rememberBody("female");
    expect(startBody(both, "")).toBe(FEMALE);
    const { replaceState } = vi.mocked(history);
    expect(replaceState.mock.calls.map(([, , url]) => String(url))).toEqual(["http://localhost:8080/?ui=1"]);
    at("http://localhost:8080/?ui=1");
    rememberBody("male");
    expect([startBody(both, ""), replaceState.mock.calls.length]).toEqual([MALE, 1]); // nothing to take out
  });
});
