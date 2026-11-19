/** Svelte action for a menu that opens under its button: it opens towards the left where it would pass the edge of the stage. */
export function inside(node: HTMLElement) {
  const stage = node.closest(".stage")?.getBoundingClientRect();
  if (stage && node.getBoundingClientRect().right > stage.right - 8) node.classList.add("flip");
}
