import { flushSync } from "svelte";
import type { BodyId } from "./bodies";
import type { DebugState } from "./debug";
import type { Head, Mode, Variant, ViewSpec } from "./engine/meta";
import type { Role } from "./engine/roles";
import type { PoseRequest, Viewer } from "./state.svelte";

/** `window.hmr`: the tools in tools/ and the pipeline's checks drive the viewer through this. */
export interface Hmr {
  /** Resolves once the methods below exist and nothing more joins the figure (state/figure.svelte.ts, `complete`). */
  ready: Promise<void>;
  setMode(mode: Mode, opacity?: number): void;
  /** Another body in the place of the one shown, in its view; resolves once it shows. */
  setBody(body: BodyId): Promise<void>;
  /** The full model or the lighter one; the lighter one has the solid view only. */
  setVariant(variant: Variant): void;
  /** Both models side by side, in one pose and one view; off: the full model alone. */
  setCompare(on: boolean): void;
  setHighlight(cells: number[]): void;
  /**
   * Structure ids by role, each role in its colour (engine/roles.ts): a list, or each id with an intensity from 0 to
   * 1. The pose's own stretch adds to `stretched`, the muscles in use of the pose or clip to the others.
   */
  setRoles(roles: Partial<Record<Role, string[] | Record<string, number>>>): void;
  /** Show the structures the pose stretches. */
  setStretchShown(on: boolean): void;
  /** Show how hard the muscles work. */
  setUseShown(on: boolean): void;
  /** Show the deep muscles through what covers them, in the solid view of the full model. */
  setDeepShown(on: boolean): void;
  /** Show the mirror image of what is shown; not while the Joints tab is open. */
  setOtherSide(on: boolean): void;
  setLayers(flags: Record<string, boolean>): void;
  /** The full model's head with its face, or the plain one (`face` of the metadata). */
  setHead(head: Head): void;
  /** Resolves once shown: a clip of the library or the open file first has its frames placed. */
  setPose(request: PoseRequest): Promise<void>;
  setView(spec: ViewSpec): void;
  render(): void;
  skinnedPositions(layer: string, indices?: number[] | null): number[][];
  setUiVisible(on: boolean): void;
  /** What the debug tab copies. */
  state(): DebugState;
  /** Rebuild a state copied from the debug tab; resolves once shown and laid out. */
  setState(state: Partial<DebugState>): Promise<void>;
}

declare global {
  interface Window {
    hmr: Partial<Hmr> & Pick<Hmr, "ready">;
  }
}

export function createApi(viewer: Viewer): Omit<Hmr, "ready"> {
  return {
    setMode: (mode, opacity) => viewer.setMode(mode, opacity),
    setBody: (body) => viewer.setBody(body),
    setVariant: (variant) => viewer.setVariant(variant),
    setCompare: (on) => viewer.setCompare(on),
    setHighlight: (cells) => viewer.setHighlight(cells),
    setRoles: (roles) => viewer.setRoles(roles),
    setStretchShown: (on) => viewer.setStretchShown(on),
    setUseShown: (on) => viewer.setUseShown(on),
    setDeepShown: (on) => viewer.setDeepShown(on),
    setOtherSide: (on) => viewer.setOtherSide(on),
    setLayers: (flags) => viewer.setLayers(flags),
    setHead: (head) => viewer.setHead(head, false),
    setPose: (request) => viewer.setPose(request),
    setView: (spec) => viewer.setView(spec),
    render: () => viewer.render(),
    skinnedPositions: (layer, indices) => viewer.figure.skinnedPositions(layer, indices),
    setUiVisible(on) {
      flushSync(() => viewer.setUiVisible(on)); // laid out before the caller's next screenshot
    },
    state: () => viewer.state(),
    setState(state) {
      let shown = Promise.resolve();
      flushSync(() => (shown = viewer.setState(state)));
      return shown.then(() => flushSync()); // a clip's frames placed meanwhile are laid out too
    },
  };
}
