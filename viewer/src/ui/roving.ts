import type { Action } from "svelte/action";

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

export const roving: Action<HTMLElement, void> = (node) => {
  let current: HTMLElement | undefined;
  let place = 0;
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
