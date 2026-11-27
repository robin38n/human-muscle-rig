import { describe, expect, it } from "vitest";
import { type Row, treeMove, typeAhead } from "./tree";

// A list as Poses shows it: a file of the library open with two poses, a closed one, then the examples.
const rows: Row[] = [
  { level: 1, open: true, name: "one.json" },
  { level: 2, name: "Arm reach" },
  { level: 2, name: "Back reach" },
  { level: 1, open: false, name: "two.json" },
  { level: 1, name: "Standing" },
  { level: 1, name: "Squat, bottom" },
];

describe("the keys of a list of rows that fold", () => {
  it("move up and down, and stop at the ends", () => {
    expect(treeMove(rows, 1, "ArrowDown")).toEqual({ focus: 2 });
    expect(treeMove(rows, 1, "ArrowUp")).toEqual({ focus: 0 });
    expect(treeMove(rows, 0, "ArrowUp")).toBeNull();
    expect(treeMove(rows, 5, "ArrowDown")).toBeNull();
  });

  it("go to the first and last row, and by ten", () => {
    expect(treeMove(rows, 3, "Home")).toEqual({ focus: 0 });
    expect(treeMove(rows, 3, "End")).toEqual({ focus: 5 });
    expect(treeMove(rows, 0, "PageDown")).toEqual({ focus: 5 });
    expect(treeMove(rows, 4, "PageUp")).toEqual({ focus: 0 });
  });

  it("open and close a row that holds others with Right and Left, and go to its first row and back", () => {
    expect(treeMove(rows, 3, "ArrowRight")).toEqual({ fold: 3, open: true });
    expect(treeMove(rows, 0, "ArrowRight")).toEqual({ focus: 1 });
    expect(treeMove(rows, 0, "ArrowLeft")).toEqual({ fold: 0, open: false });
    expect(treeMove(rows, 2, "ArrowLeft")).toEqual({ focus: 0 });
    expect(treeMove(rows, 4, "ArrowLeft")).toBeNull(); // at the top
    expect(treeMove(rows, 4, "ArrowRight")).toBeNull(); // holds none
  });

  it("do a row's action with Enter and Space, and open or close a row that holds others", () => {
    expect(treeMove(rows, 4, "Enter")).toEqual({ activate: 4 });
    expect(treeMove(rows, 1, " ")).toEqual({ activate: 1 });
    expect(treeMove(rows, 3, "Enter")).toEqual({ fold: 3, open: true });
    expect(treeMove(rows, 0, " ")).toEqual({ fold: 0, open: false });
    // a group of Anatomy holds structures and is highlighted by Enter
    expect(treeMove([{ level: 1, open: false, acts: true, name: "Biceps" }], 0, "Enter")).toEqual({ activate: 0 });
  });

  it("leave other keys alone", () => {
    expect(treeMove(rows, 1, "Tab")).toBeNull();
    expect(treeMove(rows, 1, "x")).toBeNull();
  });

  it("go to the next name that starts with what is typed, round the end", () => {
    expect(typeAhead(rows, 4, "s")).toBe(5);
    expect(typeAhead(rows, 5, "s")).toBe(4);
    expect(typeAhead(rows, 0, "st")).toBe(4);
    expect(typeAhead(rows, 4, "ss")).toBe(5); // the same letter again goes on
    expect(typeAhead(rows, 0, "BACK")).toBe(2);
    expect(typeAhead(rows, 0, "z")).toBeNull();
  });
});
