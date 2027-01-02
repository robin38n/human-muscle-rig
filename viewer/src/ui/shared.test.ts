import { beforeEach, expect, it, vi } from "vitest";

const kept: Record<string, string> = {};
beforeEach(() => {
  vi.resetModules();
  for (const key of Object.keys(kept)) delete kept[key];
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => kept[key] ?? null,
    setItem: (key: string, value: string) => (kept[key] = value),
  });
});

const shared = () => import("./shared.svelte");

it.each(["null", "3", '"open"', "[true]", "{broken", ""])(
  "folds nothing where %j is kept as the folds",
  async (text) => {
    kept["hmr.folds"] = text;
    const { folds, setFold } = await shared();
    expect(folds["section bones"]).toBeUndefined();
    setFold("section bones", true);
    expect(JSON.parse(kept["hmr.folds"])).toEqual({ "section bones": true });
  },
);

it("keeps what was folded, the rail and that the hint was seen", async () => {
  kept["hmr.folds"] = '{"section muscles": false}';
  const first = await shared();
  expect([first.folds["section muscles"], first.railShown(), first.hint.seen]).toEqual([false, true, false]);
  first.rememberRail(false);
  first.hintSeen();
  vi.resetModules();
  const next = await shared();
  expect([next.railShown(), next.hint.seen]).toEqual([false, true]);
});

it.each(["null", "{}", "1"])("shows the rail and the hint where %j is kept for them", async (text) => {
  kept["hmr.rail"] = kept["hmr.keysHint"] = text;
  const { railShown, hint } = await shared();
  expect([railShown(), hint.seen]).toEqual([true, false]);
});
