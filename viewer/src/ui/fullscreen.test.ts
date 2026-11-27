import { describe, expect, it } from "vitest";
import { FullScreen, type Screen } from "./fullscreen";

// A document whose browser grants full screen, refuses it or has none.
function browser(answer: "grant" | "refuse" | "none") {
  let element: Element | null = null;
  const asked: string[] = [];
  const screen: Screen = {
    enabled: () => answer !== "none",
    element: () => element,
    request(target) {
      asked.push("request");
      if (answer === "refuse") return Promise.reject(new TypeError("not allowed"));
      element = target;
      return Promise.resolve();
    },
    exit() {
      asked.push("exit");
      element = null;
      return Promise.resolve();
    },
  };
  return { screen, asked, leaveByEscape: () => (element = null) };
}

const stage = {} as Element;

function make(answer: "grant" | "refuse" | "none") {
  const doc = browser(answer);
  const changes: boolean[] = [];
  return { ...doc, changes, full: new FullScreen(stage, (on) => changes.push(on), doc.screen) };
}

describe("full screen", () => {
  it("takes the browser's where it is granted, and the button leaves it", async () => {
    const { full, changes, asked } = make("grant");
    await full.enter();
    expect([full.on, full.way]).toEqual([true, "browser"]);
    await full.enter(); // already in it
    await full.toggle();
    expect([full.on, full.way]).toEqual([false, null]);
    expect(asked).toEqual(["request", "exit"]);
    expect(changes).toEqual([true, false]);
  });

  it("fills the window where the browser has none or refuses it", async () => {
    for (const answer of ["none", "refuse"] as const) {
      const { full, changes, asked } = make(answer);
      await full.toggle();
      expect([full.on, full.way]).toEqual([true, "window"]);
      expect(asked).toEqual(answer === "none" ? [] : ["request"]);
      await full.leave();
      expect(full.on).toBe(false);
      expect(asked).not.toContain("exit"); // nothing of the browser's to leave
      expect(changes).toEqual([true, false]);
    }
  });

  it("ends when the browser leaves its full screen by its own ways, and only then", async () => {
    const { full, changes, leaveByEscape } = make("grant");
    await full.enter();
    full.changed(); // the change that entered it
    expect(full.on).toBe(true);
    leaveByEscape();
    full.changed();
    expect(full.on).toBe(false);
    expect(changes).toEqual([true, false]);

    const filled = make("none");
    await filled.full.enter();
    filled.full.changed(); // the browser's changes leave the window's alone
    expect(filled.full.way).toBe("window");
  });

  it("does not take the browser's when left before the browser answered", async () => {
    const { full, changes } = make("grant");
    const entering = full.enter();
    await full.leave();
    await entering;
    expect(full.on).toBe(false);
    expect(changes).toEqual([true, false]);
  });
});
