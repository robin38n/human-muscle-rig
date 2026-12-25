import type * as THREE from "three";
import { type Anchor, type Held, type Skin, type Target, Holds, nearPlane, toTarget, turned } from "../engine/holds";
import type { Limb } from "../engine/limbs";
import { type Breach, Together } from "../engine/limits";
import type { Hold, Meta, Vec3 } from "../engine/meta";
import { type Axis, type Place, moveAxis, moveBack } from "../engine/position";
import type { Angles, Rig } from "../engine/rig";
import { type DofRef, type Handle, copyAngles, gripOf, restore, setGrip } from "../engine/solver";

/** The own pose as it was taken over, which "Reset pose" returns to. */
export interface Base {
  angles: Angles;
  rootTranslation: Vec3;
  holds: Held[] | null;
  reach: string[];
}

/** The own pose as undo keeps it (state/undo.ts). */
export interface OwnSnapshot extends Omit<Base, "angles"> {
  angles: Angles | null;
  base: Base | null;
  fixed: Held[];
  legs: Limb[];
  origin: string | null;
}

/** The figure the own pose is shown on. */
export interface OwnFigure {
  /** Show these angles at this root translation, in the place of the pose or clip shown. */
  show(angles: Angles, rootTranslation: Vec3): void;
  /** The height of the lowest point of the figure as shown. */
  lowest(): number;
  /** Keep what an edit is about to change, for undo; edits of one `kind` in a run are one step (state/undo.ts). */
  record(kind?: string): void;
}

type World = ReturnType<Rig["world"]>;

/**
 * The own pose (GLOSSARY.md): named angles and a root translation, kept in place by its holds and the limbs that reach
 * to them, else standing on the floor, and the pose it started as. A change of the holds follows one rule: the limbs
 * that can no longer reach stop, the holds are pinned where they are, and the figure is placed by them, else set down
 * on the floor. An edit keeps the root where the holds do not place it; its end sets a free figure down.
 */
export class OwnPose {
  /** Shown when neither a pose of the files nor a clip is; null while one is. */
  angles = $state.raw<Angles | null>(null);
  rootTranslation = $state.raw<Vec3>([0, 0, 0]);
  /** What keeps it in place (engine/holds.ts), pins where they hold; without, it stands on the floor. */
  holds = $state.raw<Held[] | null>(null);
  /** The limbs that bend to their held foot or hand, by thigh or upper arm joint. */
  reach = $state.raw<string[]>([]);
  base = $state.raw<Base | null>(null);
  /** The pose of the opened file it was taken over from, which saving replaces; null for none. */
  origin: string | null = null;
  /** What a body can take: an edit stays within it, or comes no farther outside than the pose is already. */
  readonly body: Together;
  #start: { edit: string; angles: Angles } | null = null; // the angles an edit began with, until it ends
  #fixed: Held[] = []; // the holds with the feet of the legs that reach pinned (Holds.pinned)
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

  /** What the pose lies outside of, by more than the checks of the pipeline let pass, the farthest first. */
  get outside(): Breach[] {
    const share = ({ rule, by }: Breach) => by / (rule === "contact" ? 0.01 : 0.5);
    return this.body
      .outside(this.angles ?? {})
      .filter((b) => share(b) > 1)
      .sort((a, b) => share(b) - share(a));
  }

  /** How far a rotation may go to either side with the others as they are; the turn of a raised arm goes along. */
  room(joint: string, dof: string): [number, number] {
    return this.body.room(joint, dof, this.angles ?? {}, "limit", this.#turns(joint, dof) ? "arm_turn" : undefined);
  }

  /** The thighs, by which `reach` names the legs, right then left. */
  get legs(): string[] {
    return ["thigh_r", "thigh_l"].filter((joint) => this.#rig.index.has(joint));
  }

  /** The upper arms, by which `reach` names the arms, right then left; none where the rig has no shoulder rhythm. */
  get arms(): string[] {
    const arm = this.#meta.drivers?.shoulder_rhythm?.arm;
    return arm ? ["_r", "_l"].map((side) => arm + side).filter((joint) => this.#rig.index.has(joint)) : [];
  }

  /**
   * Whether the limb of `joint` can bend to its place: a leg when both its heel and its ball are held, an arm when
   * one anchor of its hand is.
   */
  canReach(joint: string): boolean {
    return this.#placer.limbs.canReach(
      joint,
      (this.holds ?? []).map((h) => h.anchor),
    );
  }

  /** Whether it differs from where it started. */
  get edited(): boolean {
    return (
      this.angles !== null &&
      this.base !== null &&
      (this.angles !== this.base.angles || this.holds !== this.base.holds || this.reach !== this.base.reach)
    );
  }

  /** What an anchor is held on: `pin` or the prop's id (`floor` among them); null where it is free. */
  heldOn(name: string): string | null {
    const target = this.holds?.find((h) => h.anchor.name === name)?.target;
    return target ? (target.prop ?? "pin") : null;
  }

  /**
   * An own pose of `angles` at `rootTranslation`, kept by `holds` and the limbs of `reach` that can bend to them,
   * pinned where they are in `world` (where the angles put them, by default); with `place` placed by them, else set
   * down on the floor. It is the base "Reset pose" returns to.
   */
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

  /**
   * An own pose from the frame `q` at `root` of a clip: kept by `hold` (the metadata's form; a pin where its anchor
   * is in that frame) and the limbs of `reach`, whose places are pinned there; placed by them, else on the floor.
   */
  keep(angles: Angles, hold: Hold | null, reach: string[], q: THREE.Quaternion[] | null, root: Vec3) {
    const world = q ? this.#rig.world(q, root) : undefined;
    const holds = hold && world ? this.heldIn(hold, world) : null;
    this.start(angles, root, { holds, reach, world, place: true });
  }

  /** A hold of the metadata as the own pose keeps it: a pin where its anchor is in `world`. */
  heldIn(hold: Hold, world: World): Held[] {
    return this.#placer.targets(hold).map(({ anchor, target }) => ({
      anchor,
      target: target === "pin" ? toTarget("point", this.#placer.at(anchor, world)) : target,
    }));
  }

  /** No own pose: a pose or clip is shown. */
  clear() {
    this.angles = null;
    this.holds = null;
    this.reach = [];
    [this.#fixed, this.#legs] = [[], []];
  }

  /** Held by `holds`, or free: the limbs that cannot reach stop, and the figure is placed anew. */
  hold(holds: Held[] | null) {
    if (!this.angles) return;
    this.holds = holds?.length ? holds : null;
    this.reach = this.reach.filter((joint) => this.canReach(joint));
    this.#keepHolds();
    this.place();
  }

  /** Give up the holds and set the figure down on the floor. */
  letGo() {
    this.#figure.record();
    this.hold(null);
  }

  /** One anchor held on `target` in its place among the holds, or let go (null); the others stay (`hold`). */
  holdOn(anchor: Anchor, target: Target | null) {
    this.#figure.record();
    const was = this.holds ?? [];
    const now = target ? [{ anchor, target }] : [];
    this.hold(
      was.some((h) => h.anchor === anchor) ? was.flatMap((h) => (h.anchor === anchor ? now : [h])) : [...was, ...now],
    );
  }

  /** The limb of `joint` bent to its held foot or hand, or left as it is. */
  setReach(joint: string, on: boolean) {
    if (!this.angles || (on && !this.canReach(joint))) return;
    this.#figure.record();
    this.reach = on ? [...new Set([...this.reach, joint])] : this.reach.filter((j) => j !== joint);
    this.#keepHolds();
    this.edit(this.angles);
  }

  /**
   * An edit: placed by the holds, with the limbs that reach bent to their places (the turn and the bent limbs go into
   * the angles, so that they describe what is shown), else with the root where it is. `end`: the edit ends with it.
   */
  edit(angles: Angles, end = false) {
    if (!this.holds) this.#show(angles, this.rootTranslation);
    else {
      const kept = this.#placer.keep(angles, this.#fixed, this.#legs, this.rootTranslation);
      this.#show(kept.angles, kept.root);
    }
    if (end) this.end();
  }

  /** The end of an edit (a slider let go, a drag ended): a figure free of holds is set down on the floor. */
  end() {
    this.#start = null;
    if (!this.angles || this.holds) return;
    const low = this.#figure.lowest();
    const [x, y, z] = this.rootTranslation;
    this.#show(this.angles, [x, y - low, z]);
  }

  /** Placed anew by the holds, else set down on the floor. */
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

  /** Whether a change of this rotation takes the turn of an upper arm along. */
  #turns(joint: string, dof: string): boolean {
    return dof !== "rotation" && this.body.arms.includes(joint);
  }

  /** The angles that this edit began with. */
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

  /** Rotations back to what they were when the editing started. */
  resetAngles(rotations: DofRef[]) {
    if (!this.angles || !this.base) return;
    this.#figure.record();
    this.edit(this.body.toward(this.angles, restore(this.angles, this.base.angles, rotations, this.body)), true);
  }

  /**
   * Bring one axis of a handle's place (engine/position.ts) to `value` as far as its rotations allow, like a
   * drag on the figure. The other two axes aim at `from`. Not while the figure keeps its holds.
   */
  moveHandle(handle: Handle, from: Place, axis: Axis, value: number) {
    if (!this.angles || this.holds) return;
    this.#figure.record(`move ${handle.id} ${axis}`);
    const limits = { body: this.body, start: this.#began(`${handle.id} ${axis}`, this.angles) };
    this.edit(moveAxis(this.#rig, this.angles, this.rootTranslation, handle, from, axis, value, limits));
  }

  /** One axis of a handle's place back to where it was when the editing started. */
  resetPlace(handle: Handle, axis: Axis) {
    if (!this.angles || !this.base || this.holds) return;
    this.#figure.record();
    const limits = { body: this.body, start: this.angles };
    const back = moveBack(this.#rig, this.angles, this.rootTranslation, handle, axis, this.base, limits);
    this.edit(this.body.toward(this.angles, back), true);
  }

  /** Back to the base, with its holds. */
  reset() {
    const base = this.base;
    if (!base) return;
    this.#figure.record();
    this.holds = base.holds;
    this.reach = base.reach;
    this.#show(base.angles, base.rootTranslation);
    this.#keepHolds();
  }

  /** Shown again as it is, on a figure that showed something else. */
  reshow() {
    if (this.angles) this.#figure.show(this.angles, this.rootTranslation);
  }

  /**
   * For a drag, which tries many poses: where the holds put the figure for some angles, by a placer that scans only
   * the surface lying within 3 cm of its plane now (`skin`: the surface an anchor rests with); none without holds.
   */
  lookAhead(skin: (anchor: string) => Skin): ((angles: Angles) => World) | undefined {
    if (!this.holds || !this.angles) return undefined;
    const world = this.#world();
    const near = new Map<string, Skin>();
    for (const { anchor, target } of this.#fixed) {
      if (target.kind !== "plane" || (anchor.joint !== null && !anchor.within)) continue;
      near.set(anchor.name, nearPlane(skin(anchor.name), this.#rig, world, target.direction!, 0.03));
    }
    const placer = new Holds(this.#meta, this.#rig, (anchor) => near.get(anchor) ?? skin(anchor));
    const from = this.rootTranslation;
    return (angles) => {
      const solved = this.#rig.solve(angles);
      const { turn, root } = placer.placement(solved, this.#fixed, { near: from, steps: 4 }); // the edit places it fully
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

  // The holds with the feet of the legs that reach pinned where they are in `world`.
  #keepHolds(world = this.angles ? this.#world() : undefined) {
    if (!this.holds || !world) {
      [this.#fixed, this.#legs] = [[], []];
      return;
    }
    this.#fixed = this.#placer.pinned(this.holds, this.reach, world);
    this.#legs = this.#placer.limbs.legs(this.reach, this.#fixed, world);
  }
}
