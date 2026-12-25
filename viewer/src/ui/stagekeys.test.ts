import { describe, expect, it } from "vitest";
import { keyRows, ownKey, stageKey } from "./stagekeys";
import { TABLES } from "../i18n";

const key = (key: string, mods: Partial<Record<"shiftKey" | "altKey" | "ctrlKey" | "metaKey", boolean>> = {}) => ({
  key,
  shiftKey: false,
  altKey: false,
  ctrlKey: false,
  metaKey: false,
  ...mods,
});

describe("the keys on the stage", () => {
  it("step through the list with the plain arrows, by file with PageUp and PageDown, to the ends with Home and End", () => {
    expect(stageKey(key("ArrowRight"))).toEqual({ step: { by: 1 } });
    expect(stageKey(key("ArrowDown"))).toEqual({ step: { by: 1 } });
    expect(stageKey(key("ArrowLeft"))).toEqual({ step: { by: -1 } });
    expect(stageKey(key("ArrowUp"))).toEqual({ step: { by: -1 } });
    expect(stageKey(key("PageDown"))).toEqual({ step: { group: 1 } });
    expect(stageKey(key("PageUp"))).toEqual({ step: { group: -1 } });
    expect(stageKey(key("Home"))).toEqual({ step: { to: "first" } });
    expect(stageKey(key("End"))).toEqual({ step: { to: "last" } });
  });

  it("do not step while the Joints tab is open, where a step would replace the pose being shaped", () => {
    for (const k of ["ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp", "PageDown", "PageUp", "Home", "End"]) {
      expect(stageKey(key(k), false)).toBeNull();
    }
    expect(stageKey(key(" "), false)).toEqual({ play: true });
    expect(stageKey(key("?", { shiftKey: true }), false)).toEqual({ help: true });
  });

  it("drive the player, show the other side, hide, isolate and show structures and open the help", () => {
    expect(stageKey(key(" "))).toEqual({ play: true });
    expect(stageKey(key(","))).toEqual({ frame: -1 });
    expect(stageKey(key("."))).toEqual({ frame: 1 });
    for (const s of ["s", "S"]) expect(stageKey(key(s))).toEqual({ otherSide: true }); // Caps Lock too
    for (const h of ["h", "H"]) {
      expect(stageKey(key(h))).toEqual({ hide: true });
      expect(stageKey(key(h, { shiftKey: true }))).toEqual({ showAll: true });
    }
    for (const i of ["i", "I"]) expect(stageKey(key(i))).toEqual({ isolate: true });
    for (const r of ["r", "R"]) expect(stageKey(key(r))).toEqual({ resetAll: true });
    expect(stageKey(key("?", { shiftKey: true }))).toEqual({ help: true });
  });

  it("leave the view's keys and the browser's alone: Shift, Option, Ctrl and Cmd with a key, digits, + and F", () => {
    for (const mods of [{ shiftKey: true }, { altKey: true }, { ctrlKey: true }, { metaKey: true }]) {
      for (const k of ["ArrowLeft", "s"]) expect(stageKey(key(k, mods))).toBeNull();
    }
    for (const k of ["1", "0", "+", "-", "=", "f", "F", "Tab", "Escape", "Enter"]) expect(stageKey(key(k))).toBeNull();
  });

  it("go to the figure from a control over it that has no use for them", () => {
    for (const slider of [true, false]) {
      for (const k of ["Tab", "Escape", "Enter", "ArrowLeft", "Home", "PageDown"]) {
        expect(ownKey(key(k), slider)).toBe(true);
      }
      for (const k of ["1", "0", "+", "f", ","]) expect(ownKey(key(k), slider)).toBe(false);
      expect(ownKey(key(" "), slider)).toBe(!slider); // a button acts by it, a slider leaves it to the player
      expect(ownKey(key("ArrowLeft", { shiftKey: true }), slider)).toBe(slider); // else it turns the figure
    }
  });

  it("are all named in the help, in both languages", () => {
    for (const mac of [true, false]) {
      for (const section of keyRows(mac)) {
        expect(TABLES.UI[section.title]).toBeDefined();
        for (const row of section.rows) {
          expect(row.keys.length > 0 || TABLES.UI[row.press!]).toBeTruthy();
          expect(TABLES.UI[row.label]).toHaveLength(2);
        }
      }
    }
  });
});
