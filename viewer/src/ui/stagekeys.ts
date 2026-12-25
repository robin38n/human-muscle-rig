import { CAMERA_KEYS, keyText } from "../engine/navigate";
import type { Key } from "../i18n";

// The keys on the stage that belong to the panel's lists and the player, and the rows of the keyboard help. The
// stage's other keys turn and move the view (3.8-V8b): the arrows, alone and with Shift, + and -, 1 to 6, 0, F and Shift+Z.

/** What a key on the stage asks of the lists and the player. */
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

/**
 * The action of a key pressed while the stage has focus, or null for one that is not the lists' (left to the view's
 * keys and the browser): PageUp and PageDown step through the list shown, Space plays or pauses, "," and "." step a frame,
 * "S" shows the other side, "H" hides what is highlighted or under the pointer and with Shift shows all again, "I" isolates
 * it, "R" resets all, "/" goes to the search of the list shown, "?" opens the help. Without `steps` (the Joints tab is open) the keys that step do nothing: they
 * would replace the pose being shaped.
 */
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

/**
 * Whether a control over the stage that has the focus uses a key itself; any other goes to the figure. A slider moves by
 * the arrows, Home, End and the page keys, a button or a box acts by Space and Enter, and the arrows, Home and End without
 * Shift go along the buttons.
 */
export function ownKey({ key, shiftKey }: KeyLike, slider: boolean): boolean {
  if (key === " ") return !slider;
  if (key.startsWith("Page")) return slider;
  if (/^(Arrow|Home|End)/.test(key)) return slider || !shiftKey;
  return key === "Enter" || key === "Escape" || key === "Tab";
}

/** A row of the help: the keys, each shown as a key cap, or what the pointer does (`press`), and what that is for. */
interface KeyRow {
  keys: string[];
  press?: Key;
  label: Key;
}

/** Key caps as a Mac or another computer names them; a Mac laptop reaches Home, End, PageUp and PageDown with fn. */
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

/** The help's sections: the pointer on the stage, the lists, the keys on the stage, the view, editing. */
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

// The view's keys (engine/navigate.ts), the four ways of orbiting and of panning and the two of zooming one row each.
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

/** Whether the page runs on a Mac (or an iPad), where the Command key does what Ctrl does elsewhere. */
export const onMac = () => /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
