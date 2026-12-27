import type { Action } from "svelte/action";

/** Where Up, Down, Home and End move focus along a vertical toolbar of `count` items from `at`, wrapping at the ends. */
export function roveTo(key: string, at: number, count: number): number | null {
  switch (key) {
    case "ArrowDown":
      return (at + 1) % count;
    case "ArrowUp":
      return (at - 1 + count) % count;
    case "Home":
      return 0;
    case "End":
      return count - 1;
  }
  return null;
}

/**
 * Svelte action for a vertical toolbar (the APG pattern) whose items are the buttons `.rail-button` of its children:
 * one stop of Tab, the item last focused; the arrows, Home and End move along them. What a flyout of an item holds
 * keeps its keys.
 */
export const roving: Action<HTMLElement, void> = (node) => {
  let current: HTMLElement | undefined;
  let place = 0; // of it in the list, for the one that takes over as it goes
  const items = () => [...node.querySelectorAll<HTMLElement>(":scope > * > .rail-button")];
  const sync = () => {
    const list = items();
    place = current && list.includes(current) ? list.indexOf(current) : Math.min(place, list.length - 1);
    current = list[place];
    list.forEach((item) => (item.tabIndex = item === current ? 0 : -1));
  };
  const key = (e: KeyboardEvent) => {
    const list = items();
    const at = list.indexOf(e.target as HTMLElement);
    if (at < 0 || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
    const to = roveTo(e.key, at, list.length);
    if (to === null) return;
    e.preventDefault();
    current = list[to];
    sync();
    current.focus();
  };
  const focus = (e: FocusEvent) => {
    const at = e.target as HTMLElement;
    if (at === current || !items().includes(at)) return;
    current = at;
    sync();
  };
  // items that come and go (the model's where there is a lighter model) and buttons drawn anew
  const changes = new MutationObserver(sync);
  changes.observe(node, { childList: true, subtree: true });
  sync();
  node.addEventListener("keydown", key);
  node.addEventListener("focusin", focus);
  return {
    destroy() {
      changes.disconnect();
      node.removeEventListener("keydown", key);
      node.removeEventListener("focusin", focus);
    },
  };
};
