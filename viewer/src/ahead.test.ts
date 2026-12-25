import { afterEach, expect, it, vi } from "vitest";
import { fetchFile } from "./ahead";

afterEach(() => vi.unstubAllGlobals());

it("hands over what the page asked for, once, and asks for anything else", async () => {
  const [early, anew] = [new Response("early"), new Response("anew")];
  const fetch = vi.fn(async () => anew);
  vi.stubGlobal("fetch", fetch);
  vi.stubGlobal("ahead", { "./model/a.json": Promise.resolve(early) });
  expect(await fetchFile("./model/a.json")).toBe(early);
  expect(fetch).not.toHaveBeenCalled();
  expect(await fetchFile("./model/a.json")).toBe(anew); // its body is read by then
  expect(fetch).toHaveBeenCalledWith("./model/a.json");
});

it("asks where the page asked for nothing", async () => {
  const answer = new Response();
  vi.stubGlobal("fetch", async () => answer);
  expect(await fetchFile("./model/a.json")).toBe(answer);
});
