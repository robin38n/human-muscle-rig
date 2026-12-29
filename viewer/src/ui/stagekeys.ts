import { CAMERA_KEYS, keyText } from "../engine/navigate";
import type { Key } from "../i18n";

type StageAction =
  | { step: -1 | 1 }
  | { play: true }
  | { frame: -1 | 1 }
  | { otherSide: true }
  | { hide: true }
  | { isolate: true }
  | { showAll: true }
  | { resetAll: true }
  | { search: true }
  | { help: true };

interface KeyLike {
  key: string;
  shiftKey: boolean;
  altKey: boolean;
  ctrlKey: boolean;
  metaKey: boolean;
}

export function stageKey(e: KeyLike, steps = true): StageAction | null {
  if (e.ctrlKey || e.metaKey || e.altKey) return null;
  if (e.key === "?") return { help: true };
  if (e.key === "/") return { search: true };
  if (e.key.toUpperCase() === "H") return e.shiftKey ? { showAll: true } : { hide: true };
  if (e.shiftKey) return null;
  if (e.key === "PageUp" || e.key === "PageDown") return steps ? { step: e.key === "PageUp" ? -1 : 1 } : null;
  if (e.key === " ") return { play: true };
  if (e.key === "," || e.key === ".") return { frame: e.key === "," ? -1 : 1 };
  if (e.key.toUpperCase() === "S") return { otherSide: true };
  if (e.key.toUpperCase() === "I") return { isolate: true };
  if (e.key.toUpperCase() === "R") return { resetAll: true };
  return null;
}

export function ownKey({ key, shiftKey }: KeyLike, slider: boolean): boolean {
  if (key === " ") return !slider;
  if (key.startsWith("Page")) return slider;
  if (/^(Arrow|Home|End)/.test(key)) return slider || !shiftKey;
  return key === "Enter" || key === "Escape" || key === "Tab";
}

interface KeyRow {
  keys: string[];
  press?: Key;
  label: Key;
}

export function caps(mac: boolean) {
  return {
    up: "↑",
    down: "↓",
    left: "←",
    right: "→",
    home: mac ? "fn ←" : "Home",
    end: mac ? "fn →" : "End",
    pageUp: mac ? "fn ↑" : "Page Up",
    pageDown: mac ? "fn ↓" : "Page Down",
    undo: mac ? "⌘ Z" : "Ctrl Z",
    redo: mac ? "⇧ ⌘ Z" : "Ctrl Shift Z",
  };
}

export function keyRows(mac: boolean): { title: Key; note?: Key; rows: KeyRow[] }[] {
  const k = caps(mac);
  const pointer = (press: Key, label: Key): KeyRow => ({ keys: [], press, label });
  return [
    {
      title: "helpPointer",
      rows: [
        pointer("pointerDrag", "doesTurn"),
        pointer("pointerRightDrag", "doesMove"),
        pointer("pointerWheel", "doesZoom"),
        pointer("aClick", "doesPick"),
        pointer("twoClicks", "doesCome"),
        pointer("pointerRight", "doesAsk"),
      ],
    },
    {
      title: "helpTrackpad",
      rows: [pointer("scrollUse", "doesTurnOrZoom"), pointer("padShift", "doesPan"), pointer("padPinch", "doesPinch")],
    },
    {
      title: "helpLists",
      rows: [
        { keys: [k.up, k.down], label: "keyUpDown" },
        { keys: [k.left, k.right], label: "keyLeftRight" },
        { keys: [k.home, k.end], label: "keyHomeEnd" },
        { keys: [k.pageUp, k.pageDown], label: "keyPage" },
        { keys: ["Enter", "Space"], label: "keyEnter" },
        { keys: ["a–z"], label: "keyLetters" },
        { keys: ["/"], label: "keySlash" },
      ],
    },
    {
      title: "helpStage",
      note: "helpStageNote",
      rows: [
        { keys: [k.pageUp, k.pageDown], label: "keyStep" },
        { keys: ["Space"], label: "keyPlay" },
        { keys: [",", "."], label: "keyFrame" },
        { keys: ["S"], label: "keyOtherSide" },
        { keys: ["H"], label: "keyHide" },
        { keys: ["I"], label: "keyIsolate" },
        { keys: [mac ? "⇧ H" : "Shift H"], label: "keyShowAll" },
        { keys: ["Esc"], label: "keyBack" },
        { keys: ["R"], label: "keyResetAll" },
        { keys: ["?"], label: "keyHelp" },
      ],
    },
    { title: "helpView", note: "helpViewNote", rows: viewRows(mac) },
    {
      title: "helpEdit",
      rows: [
        { keys: [k.undo], label: "keyUndo" },
        { keys: [k.redo], label: "keyRedo" },
      ],
    },
  ];
}

function viewRows(mac: boolean): KeyRow[] {
  const together: Record<string, Key> = { orbit: "doesTurn", pan: "doesPan", zoom: "viewZoom", frame: "keyFit" };
  const rows: (KeyRow & { group: string })[] = [];
  for (const k of CAMERA_KEYS) {
    const group = k.id.split("-")[0];
    const keys = k.keys.map((combo) => keyText(combo, mac));
    const row = group in together ? rows.find((r) => r.group === group) : undefined;
    if (row) row.keys.push(...keys);
    else rows.push({ group, keys, label: together[group] ?? k.label });
  }
  return rows.map(({ keys, label }) => ({ keys, label }));
}

export const onMac = () => /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
