import { expect, it, vi } from "vitest";
import { figureKeys } from "./figurekeys";

it("gives a slider the focus that Safari gives it none of", () => {
  const window = new EventTarget();
  vi.stubGlobal("window", window);
  vi.stubGlobal("document", { activeElement: null, body: {} });
  const node = new EventTarget();
  const canvas = { classList: { toggle() {} } };
  figureKeys(node as unknown as HTMLElement, canvas as unknown as HTMLCanvasElement);
  const slider = { closest: () => null, matches: () => true, focus: vi.fn() };
  node.dispatchEvent(Object.defineProperty(new Event("mousedown"), "target", { value: slider }));
  window.dispatchEvent(new Event("mouseup"));
  expect(slider.focus).toHaveBeenCalled();
});
