import { flushSync } from "svelte";
import type { Mode, ViewSpec } from "./engine/meta";
import type { PoseRequest, Viewer } from "./state.svelte";

/** `window.hmr`: the tools in tools/ and the pipeline's checks drive the viewer through this. */
export interface Hmr {
  /** Resolves once the model is loaded and the methods below exist. */
  ready: Promise<void>;
  setMode(mode: Mode, opacity?: number): void;
  setHighlight(cells: number[]): void;
  setLayers(flags: Record<string, boolean>): void;
  setPose(request: PoseRequest): void;
  setView(spec: ViewSpec): void;
  render(): void;
  skinnedPositions(layer: string, indices?: number[] | null): number[][];
  setUiVisible(on: boolean): void;
}

declare global {
  interface Window {
    hmr: Partial<Hmr> & Pick<Hmr, "ready">;
  }
}

export function createApi(viewer: Viewer): Omit<Hmr, "ready"> {
  return {
    setMode: (mode, opacity) => viewer.setMode(mode, opacity),
    setHighlight: (cells) => viewer.setHighlight(cells),
    setLayers: (flags) => viewer.setLayers(flags),
    setPose: (request) => viewer.setPose(request),
    setView: (spec) => viewer.setView(spec),
    render: () => viewer.render(),
    skinnedPositions: (layer, indices) => viewer.skinnedPositions(layer, indices),
    setUiVisible(on) {
      viewer.uiVisible = on;
      flushSync(); // hidden before the caller's next screenshot
    },
  };
}
