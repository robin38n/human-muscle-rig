import type { Action } from "svelte/action";

// The keys of a list of rows that fold (the APG tree view): one stop for Tab, Up and Down move, Right and Left open and
// close a row that holds others or go to its first row and back to its parent, Home and End, PageUp and PageDown by ten,
// and typed letters go to the next name that starts with them. A row may end in buttons of its own (cells): Right goes
// into them, Left back out.

/** A row as the keys see it. */
export interface Row {
  level: number; // 1 at the top
  open?: boolean; // a row that holds others: whether they show; undefined for one that holds none
  acts?: boolean; // Enter and Space do its action, not open or close it (a row that holds others and acts)
  name: string; // what typed letters match
}

/** What a key asks for: focus on a row, a row opened or closed, a row's action; null for nothing. */
export type Move = { focus: number } | { fold: number; open: boolean } | { activate: number } | null;

const PAGE = 10;

/** The move a key asks for in `rows` (the rows that show, in order) from row `at`. */
export function treeMove(rows: Row[], at: number, key: string): Move {
  const row = rows[at];
  if (!row) return rows.length ? { focus: 0 } : null;
  const parent = () => {
    for (let i = at - 1; i >= 0; i--) if (rows[i].level < row.level) return { focus: i };
    return null;
  };
  switch (key) {
    case "ArrowDown":
      return at + 1 < rows.length ? { focus: at + 1 } : null;
    case "ArrowUp":
      return at > 0 ? { focus: at - 1 } : null;
    case "Home":
      return { focus: 0 };
    case "End":
      return { focus: rows.length - 1 };
    case "PageDown":
      return { focus: Math.min(rows.length - 1, at + PAGE) };
    case "PageUp":
      return { focus: Math.max(0, at - PAGE) };
    case "ArrowRight":
      if (row.open === false) return { fold: at, open: true };
      return row.open && rows[at + 1]?.level > row.level ? { focus: at + 1 } : null;
    case "ArrowLeft":
      return row.open ? { fold: at, open: false } : parent();
    case "Enter":
    case " ":
      return row.open === undefined || row.acts ? { activate: at } : { fold: at, open: !row.open };
  }
  return null;
}

/**
 * The row typed letters go to: the next one after `at` whose name starts with them, round the end; the same letter
 * typed again goes on to the next row that starts with it.
 */
export function typeAhead(rows: Row[], at: number, typed: string): number | null {
  const text = typed.toLowerCase();
  const again = [...text].every((c) => c === text[0]);
  const want = again ? text[0] : text;
  const from = again ? at + 1 : at;
  for (let k = 0; k < rows.length; k++) {
    const i = (((from + k) % rows.length) + rows.length) % rows.length;
    if (rows[i].name.trim().toLowerCase().startsWith(want)) return i;
  }
  return null;
}

interface TreeOptions {
  /** Focus moved to a row by a key: `id` is its `data-id`. */
  onfocus?: (id: string, row: HTMLElement) => void;
  /** Enter or Space on a row whose action that is, or a click on it. */
  onactivate?: (id: string, row: HTMLElement) => void;
  /** A row that holds others opened or closed. */
  onfold?: (id: string, open: boolean) => void;
  /** "/" pressed on a row: the list's filter takes focus. */
  onfilter?: () => void;
  /** A digit that no name starts with: the figure shows a side by it. */
  ondigit?: (e: KeyboardEvent) => void;
  /** The menu of a row asked for, by the right button or a key, at a place on it; whether it has one. */
  onmenu?: (row: HTMLElement, at: { x: number; y: number }) => boolean;
}

const TYPED_FOR = 600; // ms a typed letter waits for the next one of the same name

/**
 * Svelte action for a `role="tree"` element whose rows are `role="treeitem"` elements with a `data-id` and an
 * `aria-level` (else their nesting gives it); a row that holds others carries `aria-expanded` (and `data-acts` where Enter does its action), a click on its `data-fold`
 * part opens or closes it, and buttons beside it whose `data-cell` is its `data-id` are reached with Right. The action keeps one row in
 * the Tab order: the one last focused while focus is in the tree, else the selected one, else the first.
 */
export const tree: Action<HTMLElement, TreeOptions> = (node, initial) => {
  let options = initial ?? {};
  let current: HTMLElement | null = null;
  let typed = "";
  let timer: ReturnType<typeof setTimeout> | undefined;

  // the rows that show: those of a row that is closed are not drawn
  const rows = () => [...node.querySelectorAll<HTMLElement>('[role="treeitem"]')];
  const rowOf = (el: EventTarget | null) =>
    el instanceof Element ? el.closest<HTMLElement>('[role="treeitem"]') : null;
  const level = (el: HTMLElement) => {
    const given = Number(el.getAttribute("aria-level"));
    if (given) return given;
    let n = 0;
    for (
      let at: HTMLElement | null = el;
      at && at !== node;
      at = at.parentElement?.closest('[role="treeitem"]') ?? null
    )
      n++;
    return n;
  };
  const describe = (el: HTMLElement): Row => {
    const expanded = el.getAttribute("aria-expanded");
    return {
      level: level(el),
      open: expanded === null ? undefined : expanded === "true",
      acts: el.dataset.acts !== undefined,
      name: el.dataset.name ?? el.textContent ?? "",
    };
  };
  const cells = (row: HTMLElement) =>
    [...node.querySelectorAll<HTMLElement>("[data-cell]")].filter(
      (c) => c.dataset.cell === row.dataset.id && !c.matches(":disabled"),
    );
  const rowOfCell = (cell: HTMLElement) => rows().find((r) => r.dataset.id === cell.dataset.cell) ?? null;

  // exactly one row takes Tab
  function settle() {
    const all = rows();
    const within = node.contains(document.activeElement);
    if (!within || !current || !all.includes(current)) {
      current =
        all.find((r) => r.getAttribute("aria-selected") === "true") ??
        (current && all.includes(current) ? current : all[0]) ??
        null;
    }
    for (const r of node.querySelectorAll<HTMLElement>('[role="treeitem"]')) {
      const stop = r === current ? "0" : "-1";
      if (r.getAttribute("tabindex") !== stop) r.setAttribute("tabindex", stop);
    }
    for (const c of node.querySelectorAll<HTMLElement>("[data-cell]"))
      if (c.getAttribute("tabindex") !== "-1") c.setAttribute("tabindex", "-1");
  }

  function focus(el: HTMLElement, row: HTMLElement = el) {
    current = row;
    settle();
    el.focus({ preventScroll: true });
    el.scrollIntoView({ block: "nearest" });
  }

  function keydown(e: KeyboardEvent) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    // in a row's buttons: Left and Right go along them and out, Up and Down to the row above or below
    const cell = e.target instanceof HTMLElement ? e.target.closest<HTMLElement>("[data-cell]") : null;
    const row = cell ? rowOfCell(cell) : rowOf(e.target);
    if (!row || !node.contains(row)) return;
    const all = rows();
    const at = all.indexOf(row);
    if (cell) {
      const list = cells(row);
      const i = list.indexOf(cell);
      const to =
        e.key === "ArrowRight"
          ? list[i + 1]
          : e.key === "ArrowLeft"
            ? (list[i - 1] ?? row)
            : e.key === "ArrowDown"
              ? all[at + 1]
              : e.key === "ArrowUp"
                ? all[at - 1]
                : undefined;
      if (e.key === "ArrowRight" || e.key === "ArrowLeft" || e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        if (to) focus(to, list.includes(to) ? row : to);
      }
      return;
    }
    if (e.key === "/" && options.onfilter) {
      e.preventDefault();
      options.onfilter();
      return;
    }
    const letter = e.key.length === 1 && (e.key !== " " || typed !== "");
    if (letter) {
      e.preventDefault();
      typed += e.key;
      clearTimeout(timer);
      timer = setTimeout(() => (typed = ""), TYPED_FOR);
      const i = typeAhead(all.map(describe), at, typed);
      if (i === null && /\d/.test(e.key)) options.ondigit?.(e);
      if (i !== null && i !== at) {
        focus(all[i]);
        options.onfocus?.(all[i].dataset.id ?? "", all[i]);
      }
      return;
    }
    const described = all.map(describe);
    let move = treeMove(described, at, e.key);
    if (!move && e.key === "ArrowRight" && described[at].open === undefined) {
      const first = cells(row)[0];
      if (first) {
        e.preventDefault();
        focus(first, row);
      }
      return;
    }
    if (!move) {
      if (e.key.startsWith("Arrow") || e.key === "Home" || e.key === "End" || e.key.startsWith("Page"))
        e.preventDefault();
      return;
    }
    e.preventDefault();
    if ("focus" in move) {
      const to = all[move.focus];
      if (to === row) return;
      focus(to);
      options.onfocus?.(to.dataset.id ?? "", to);
    } else if ("fold" in move) options.onfold?.(all[move.fold].dataset.id ?? "", move.open);
    else options.onactivate?.(all[move.activate].dataset.id ?? "", all[move.activate]);
  }

  function click(e: MouseEvent) {
    const row = rowOf(e.target);
    if (!row || !node.contains(row) || (e.target as Element).closest("[data-cell]")) return;
    current = row;
    settle();
    const { open, acts } = describe(row);
    const twirl = (e.target as Element).closest("[data-fold]");
    if (open !== undefined && (twirl || !acts)) options.onfold?.(row.dataset.id ?? "", !open);
    else options.onactivate?.(row.dataset.id ?? "", row);
  }

  function contextmenu(e: MouseEvent) {
    const row = rowOf(e.target);
    if (!row || !node.contains(row)) return;
    const { left, top, right, bottom } = row.getBoundingClientRect();
    const on = (v: number, from: number, to: number) => Math.max(from, Math.min(v, to)); // a key's place may be off it
    const at = { x: on(e.clientX, left, right), y: on(e.clientY, top, bottom) };
    if (options.onmenu?.(row, at)) e.preventDefault();
  }

  function focusin(e: FocusEvent) {
    const row = rowOf(e.target);
    if (row && node.contains(row)) current = row;
    settle();
  }
  const focusout = () => queueMicrotask(settle);

  const watch = new MutationObserver(settle);
  watch.observe(node, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ["aria-selected", "hidden"],
  });
  node.addEventListener("keydown", keydown);
  node.addEventListener("click", click);
  node.addEventListener("contextmenu", contextmenu);
  node.addEventListener("focusin", focusin);
  node.addEventListener("focusout", focusout);
  settle();

  return {
    update(next) {
      options = next ?? {};
    },
    destroy() {
      watch.disconnect();
      clearTimeout(timer);
      node.removeEventListener("keydown", keydown);
      node.removeEventListener("click", click);
      node.removeEventListener("contextmenu", contextmenu);
      node.removeEventListener("focusin", focusin);
      node.removeEventListener("focusout", focusout);
    },
  };
};

/** An id for the DOM from any key: what `aria-owns` and `aria-describedby` can name. */
export const domId = (key: string) => "t-" + key.replace(/[^\w-]/g, "-");

/** Focus the row of a tree that takes Tab. */
export function focusTree(node: HTMLElement | null | undefined) {
  node?.querySelector<HTMLElement>('[role="treeitem"][tabindex="0"]')?.focus();
}
