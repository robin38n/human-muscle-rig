import type * as THREE from "three";
import {
  type Anchor,
  type Held,
  type Skin,
  type Target,
  Holds,
  liesOver,
  nearPlane,
  toTarget,
  turned,
} from "../engine/holds";
import type { Limb } from "../engine/limbs";
import { type Breach, Together } from "../engine/limits";
import type { Hold, Meta, PropSpec, Vec3 } from "../engine/meta";
import { type Axis, type Place, moveAxis, moveBack } from "../engine/position";
import type { Angles, Rig } from "../engine/rig";
import { type DofRef, type Handle, copyAngles, gripOf, restore, setGrip } from "../engine/solver";

export interface Base {
  angles: Angles;
  rootTranslation: Vec3;
  holds: Held[] | null;
  reach: string[];
}

export interface OwnSnapshot extends Omit<Base, "angles"> {
  angles: Angles | null;
  base: Base | null;
  fixed: Held[];
  legs: Limb[];
  origin: string | null;
}

export interface OwnFigure {
  show(angles: Angles, rootTranslation: Vec3): void;
  lowest(): number;
  record(kind?: string): void;
  props(): PropSpec[];
}

type World = ReturnType<Rig["world"]>;

export class OwnPose {
  angles = $state.raw<Angles | null>(null);
  rootTranslation = $state.raw<Vec3>([0, 0, 0]);
  holds = $state.raw<Held[] | null>(null);
  reach = $state.raw<string[]>([]);
  base = $state.raw<Base | null>(null);
  origin: string | null = null;
  readonly body: Together;
  #start: { edit: string; angles: Angles } | null = null;
  #fixed: Held[] = [];
  #legs: Limb[] = [];
  readonly #rig: Rig;
  readonly #meta: Meta;
  readonly #placer: Holds;
  readonly #figure: OwnFigure;

  constructor(rig: Rig, meta: Meta, placer: Holds, figure: OwnFigure) {
    this.#rig = rig;
    this.#meta = meta;
    this.#placer = placer;
    this.#figure = figure;
    this.body = new Together(rig, meta);
  }

  get outside(): Breach[] {
    const share = ({ rule, by }: Breach) => by / (rule === "contact" ? 0.01 : 0.5);
    return this.body
      .outside(this.angles ?? {})
      .filter((b) => share(b) > 1)
      .sort((a, b) => share(b) - share(a));
  }

  room(joint: string, dof: string): [number, number] {
    return this.body.room(joint, dof, this.angles ?? {}, "limit", this.#turns(joint, dof) ? "arm_turn" : undefined);
  }

  get legs(): string[] {
    return ["thigh_r", "thigh_l"].filter((joint) => this.#rig.index.has(joint));
  }

  get arms(): string[] {
    const arm = this.#meta.drivers?.shoulder_rhythm?.arm;
    return arm ? ["_r", "_l"].map((side) => arm + side).filter((joint) => this.#rig.index.has(joint)) : [];
  }

  canReach(joint: string): boolean {
    return this.#placer.limbs.canReach(
      joint,
      (this.holds ?? []).map((h) => h.anchor),
    );
  }

  get edited(): boolean {
    return (
      this.angles !== null &&
      this.base !== null &&
      (this.angles !== this.base.angles || this.holds !== this.base.holds || this.reach !== this.base.reach)
    );
  }

  heldOn(name: string): string | null {
    const target = this.holds?.find((h) => h.anchor.name === name)?.target;
    return target ? (target.prop ?? "pin") : null;
  }

  start(
    angles: Angles,
    rootTranslation: Vec3,
    {
      holds = null,
      reach = [],
      origin = null,
      world,
      place = false,
    }: { holds?: Held[] | null; reach?: string[]; origin?: string | null; world?: World; place?: boolean } = {},
  ) {
    this.origin = origin;
    this.#show(angles, rootTranslation);
    this.holds = holds?.length ? holds : null;
    this.reach = reach.filter((joint) => this.canReach(joint));
    this.#keepHolds(world);
    if (place) this.place();
    this.base = { angles: this.angles!, rootTranslation: this.rootTranslation, holds: this.holds, reach: this.reach };
  }

  keep(angles: Angles, hold: Hold | null, reach: string[], q: THREE.Quaternion[] | null, root: Vec3) {
    const world = q ? this.#rig.world(q, root) : undefined;
    const holds = hold && world ? this.heldIn(hold, world) : null;
    this.start(angles, root, { holds, reach, world, place: true });
  }

  heldIn(hold: Hold, world: World): Held[] {
    return this.#placer.targets(hold, this.#figure.props()).map(({ anchor, target }) => ({
      anchor,
      target: target === "pin" ? toTarget("point", this.#placer.at(anchor, world)) : target,
    }));
  }

  clear() {
    this.angles = null;
    this.holds = null;
    this.reach = [];
    [this.#fixed, this.#legs] = [[], []];
  }

  hold(holds: Held[] | null) {
    if (!this.angles) return;
    this.holds = holds?.length ? holds : null;
    this.reach = this.reach.filter((joint) => this.canReach(joint));
    this.#keepHolds();
    this.place();
  }

  letGo() {
    this.#figure.record();
    this.hold(null);
  }

  letGoOfWhatIsGone() {
    const there = this.#there(this.holds);
    if (there !== this.holds) this.hold(there);
  }

  #there(holds: Held[] | null): Held[] | null {
    const props = new Set(["floor", ...this.#figure.props().map((p) => p.id)]);
    const there = holds?.filter(({ target: { prop } }) => !prop || props.has(prop)) ?? [];
    return there.length === (holds?.length ?? 0) ? holds : there.length ? there : null;
  }

  holdOn(anchor: Anchor, target: Target | null) {
    this.#figure.record();
    const was = this.holds ?? [];
    const now = target ? [{ anchor, target }] : [];
    this.hold(
      was.some((h) => h.anchor === anchor) ? was.flatMap((h) => (h.anchor === anchor ? now : [h])) : [...was, ...now],
    );
  }

  setReach(joint: string, on: boolean) {
    if (!this.angles || (on && !this.canReach(joint))) return;
    this.#figure.record();
    this.reach = on ? [...new Set([...this.reach, joint])] : this.reach.filter((j) => j !== joint);
    this.#keepHolds();
    this.edit(this.angles);
  }

  edit(angles: Angles, end = false) {
    if (!this.holds) this.#show(angles, this.rootTranslation);
    else {
      const kept = this.#placer.keep(angles, this.#fixed, this.#legs, this.rootTranslation);
      this.#show(kept.angles, kept.root);
    }
    if (end) this.end();
  }

  end() {
    this.#start = null;
    if (!this.angles || this.holds) return;
    const low = this.#figure.lowest();
    const [x, y, z] = this.rootTranslation;
    this.#show(this.angles, [x, y - low, z]);
  }

  place() {
    if (!this.angles) return;
    if (this.holds) this.edit(this.angles);
    else this.end();
  }

  setAngle(joint: string, dof: string, value: number) {
    this.#figure.record(`angle ${joint} ${dof}`);
    const now = this.angles ?? {};
    const start = this.#began(`${joint} ${dof}`, now);
    const next = copyAngles(now);
    (next[joint] ??= {})[dof] = value;
    if (this.#turns(joint, dof)) {
      next[joint].rotation = this.body.turnAlong(joint, start, now, next);
      this.edit(this.body.yielded(now, next, [{ joint, dof: "rotation", rule: "arm_turn" }]));
    } else this.edit(this.body.toward(now, next));
  }

  #turns(joint: string, dof: string): boolean {
    return dof !== "rotation" && this.body.arms.includes(joint);
  }

  #began(edit: string, now: Angles): Angles {
    if (this.#start?.edit !== edit) this.#start = { edit, angles: now };
    return this.#start.angles;
  }

  grip(handle: Handle): number {
    return gripOf(this.#rig, this.angles ?? {}, handle.grip);
  }

  setGrip(handle: Handle, value: number) {
    this.#figure.record(`grip ${handle.id}`);
    const now = this.angles ?? {};
    this.edit(this.body.toward(now, setGrip(this.#rig, now, handle.grip, value)));
  }

  resetAngles(rotations: DofRef[]) {
    if (!this.angles || !this.base) return;
    this.#figure.record();
    this.edit(this.body.toward(this.angles, restore(this.angles, this.base.angles, rotations, this.body)), true);
  }

  moveHandle(handle: Handle, from: Place, axis: Axis, value: number) {
    if (!this.angles || this.holds) return;
    this.#figure.record(`move ${handle.id} ${axis}`);
    const limits = { body: this.body, start: this.#began(`${handle.id} ${axis}`, this.angles) };
    this.edit(moveAxis(this.#rig, this.angles, this.rootTranslation, handle, from, axis, value, limits));
  }

  resetPlace(handle: Handle, axis: Axis) {
    if (!this.angles || !this.base || this.holds) return;
    this.#figure.record();
    const limits = { body: this.body, start: this.angles };
    const back = moveBack(this.#rig, this.angles, this.rootTranslation, handle, axis, this.base, limits);
    this.edit(this.body.toward(this.angles, back), true);
  }

  reset() {
    const base = this.base;
    if (!base) return;
    this.#figure.record();
    this.holds = this.#there(base.holds);
    if (this.holds !== base.holds)
      this.base = { ...base, holds: this.holds, reach: base.reach.filter((joint) => this.canReach(joint)) };
    this.reach = this.base!.reach;
    this.#show(base.angles, base.rootTranslation);
    this.#keepHolds();
  }

  reshow() {
    if (this.angles) this.#figure.show(this.angles, this.rootTranslation);
  }

  lookAhead(skin: (anchor: string) => Skin): ((angles: Angles) => World) | undefined {
    if (!this.holds || !this.angles) return undefined;
    const world = this.#world();
    const near = new Map<string, Skin>();
    for (const { anchor, target } of this.#fixed) {
      if (target.kind !== "plane" || (anchor.joint !== null && !anchor.within)) continue;
      const over = this.#placer.lying(this.#fixed) ? (x: number, z: number) => liesOver(target, x, z) : undefined;
      near.set(anchor.name, nearPlane(skin(anchor.name), this.#rig, world, target.direction!, 0.03, over));
    }
    const placer = new Holds(this.#meta, this.#rig, (anchor) => near.get(anchor) ?? skin(anchor));
    const from = this.rootTranslation;
    return (angles) => {
      const solved = this.#rig.solve(angles);
      const { turn, root } = placer.placement(solved, this.#fixed, { near: from, steps: 4 });
      return this.#rig.world(turned(solved, turn), root);
    };
  }

  snapshot(): OwnSnapshot {
    const { angles, rootTranslation, holds, reach, base, origin } = this;
    return { angles, rootTranslation, holds, reach, base, fixed: this.#fixed, legs: this.#legs, origin };
  }

  restore(s: OwnSnapshot) {
    if (!s.angles) return;
    this.holds = s.holds;
    this.reach = s.reach;
    this.origin = s.origin;
    this.#show(s.angles, s.rootTranslation);
    [this.#fixed, this.#legs] = [s.fixed, s.legs];
    this.base = s.base;
  }

  #show(angles: Angles, rootTranslation: Vec3) {
    this.angles = angles;
    this.rootTranslation = rootTranslation;
    this.#figure.show(angles, rootTranslation);
  }

  #world(): World {
    return this.#rig.world(this.#rig.solve(this.angles!), this.rootTranslation);
  }

  #keepHolds(world = this.angles ? this.#world() : undefined) {
    if (!this.holds || !world) {
      [this.#fixed, this.#legs] = [[], []];
      return;
    }
    this.#fixed = this.#placer.pinned(this.holds, this.reach, world);
    this.#legs = this.#placer.limbs.legs(this.reach, this.#fixed, world);
  }
}
