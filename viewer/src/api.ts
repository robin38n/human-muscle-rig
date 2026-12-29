import { flushSync } from "svelte";
import type { BodyId } from "./bodies";
import type { DebugState } from "./debug";
import type { Head, Mode, Variant, ViewSpec } from "./engine/meta";
import type { Role } from "./engine/roles";
import type { PoseRequest, Viewer } from "./state.svelte";

export interface Hmr {
  ready: Promise<void>;
  setMode(mode: Mode, opacity?: number): void;
  setBody(body: BodyId): Promise<void>;
  setVariant(variant: Variant): void;
  setCompare(on: boolean): void;
  setHighlight(cells: number[]): void;
  setRoles(roles: Partial<Record<Role, string[] | Record<string, number>>>): void;
  setStretchShown(on: boolean): void;
  setUseShown(on: boolean): void;
  setDeepShown(on: boolean): void;
  setOtherSide(on: boolean): void;
  setLayers(flags: Record<string, boolean>): void;
  setHead(head: Head): void;
  setPose(request: PoseRequest): Promise<void>;
  setView(spec: ViewSpec): void;
  render(): void;
  skinnedPositions(layer: string, indices?: number[] | null): number[][];
  setUiVisible(on: boolean): void;
  state(): DebugState;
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
      flushSync(() => viewer.setUiVisible(on));
    },
    state: () => viewer.state(),
    setState(state) {
      let shown = Promise.resolve();
      flushSync(() => (shown = viewer.setState(state)));
      return shown.then(() => flushSync());
    },
  };
}
