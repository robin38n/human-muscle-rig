import * as THREE from "three";
import { type CameraAction, FARTHEST, NEAREST, PAN_STEP, PRESETS } from "../engine/navigate";
import {
  type Fill,
  type Lens,
  type Side,
  type Sight,
  alike,
  axesOf,
  centred,
  deepened,
  filled,
  fitted,
  halfAt,
  moved,
  seen,
  spanFor,
  turned,
  turnedInPlace,
  zoomed,
} from "../engine/sight";
import { HOME, type View } from "../engine/view";

export interface Limb {
  joint: number;
  from: THREE.Vector3;
  to: THREE.Vector3;
  thick: number;
}

export interface Spot {
  joint: number;
  offset: THREE.Vector3;
}

export interface Subject {
  extent(): THREE.Vector3[];
  equipment(): THREE.Vector3[];
  hiddenFrom(out: THREE.Vector3): number;
  limbs(drawn: boolean): Limb[];
  skinDrawn(): THREE.Vector3[];
  spotAt(place: THREE.Vector3, drawn?: boolean): Spot;
  whereIs(spot: Spot, drawn?: boolean): THREE.Vector3;
  readonly arrived: number;
  readonly clip: string | null;
}

interface Left {
  sight: Sight;
  keeps: "whole" | Spot;
  framed: { turning: boolean } | null;
  chosen: boolean;
  aimed: boolean;
}

const { clamp, degToRad } = THREE.MathUtils;
const WHOLE: Fill = { x: 1.03, y: 1.03 };
const SNUG: Fill = { x: 0.97, y: 0.97 };
const PART: Fill = { x: 0.62, y: 0.62 };
const CLOSE = 0.32;
const HARDLY = 0.55;
const ENOUGH = 0.7;
const LEVEL = degToRad(30);
const LONG = 0.8;
const HIDDEN = 0.1;
const BESIDE = 1.25;
const SMALL = 0.55;
const ASIDE = 0.22;
const LEASH = 0.7;
const FLESH = 0.6;
const TOUCH = 0.1;
const CALM = 0.3;
const TAUT = 0.6;
const CATCH = 0.18;
const HOMEWARD = 0.6;
const TURN = 0.5;
const STEP = 0.2;
const NOTCH = 0.16;
const HOLD = 0.35;
const STILL = 0.4;
const VIEWS = 20;

export class Framing {
  #margins = { x: 60, y: 48 };
  readonly #view: View;
  readonly #subject: () => Subject;
  readonly #flows: () => boolean;
  #mine: Sight | null = null;
  #keeps: "whole" | Spot | null = null;
  #framed: { turning: boolean } | null = null;
  #home = HOME;
  #chosen = false;
  #aimed = false;
  #passing = false;
  #views: Left[] = [];
  #still = 0;

  constructor(view: View, subject: () => Subject, flows: () => boolean) {
    this.#view = view;
    this.#subject = subject;
    this.#flows = flows;
  }

  setMargins(margins: { x: number; y: number }) {
    if (margins.x === this.#margins.x && margins.y === this.#margins.y) return;
    this.#margins = margins;
    if (this.#framed && this.#own) this.#frame(this.#framed.turning, this.#view.sight);
  }

  reset(mirrored = false) {
    this.#byHand(() => {
      this.#home = { ...HOME, azimuth: mirrored ? -HOME.azimuth : HOME.azimuth };
      this.#chosen = false;
      this.#frame(true, this.#telling(this.#subject().extent()), HOMEWARD);
    });
  }

  get goesBack(): boolean {
    return this.#views.length > 0;
  }

  forget() {
    [this.#views, this.#still] = [[], STILL];
  }

  follow(change: () => number) {
    const whole = this.#isWhole();
    const spot = whole ? null : this.#subject().spotAt(this.#view.sight.target);
    const seconds = change();
    if (spot) {
      this.#keeps = spot;
      this.#look(seconds ? {} : { target: this.#subject().whereIs(spot) });
      return;
    }
    const { sight } = this.#view;
    const { fill, lens } = this.#room();
    const points = this.#subject().extent();
    const side = this.#chosen ? sight : this.#telling(points);
    const stays =
      Math.abs(side.azimuth - sight.azimuth) < 1e-3 &&
      spanFor(points, sight, lens, fill) <= sight.span &&
      this.#well(this.#fitted(side, true));
    if (stays) this.#look({}, 0, "whole");
    else this.#frame(true, side, seconds);
  }

  hold() {
    if (this.#keeping !== "whole") return;
    if (spanFor(this.#subject().extent(), this.#view.sight, this.#view.lens(), SNUG) > this.#view.sight.span)
      this.#frame(true, this.#view.sight, HOLD);
  }

  reshaped(before: Lens) {
    if (this.#framed && this.#own) this.#frame(this.#framed.turning, this.#view.sight);
    else if (this.#isWhole(before)) this.#widen();
  }

  across() {
    const { target, azimuth } = this.#view.sight;
    const own = this.#own;
    this.#view.arrive();
    this.#view.look({ azimuth: -azimuth, target: new THREE.Vector3(-target.x, target.y, target.z) });
    if (own) this.#mine = this.#view.sight;
    this.#home = { ...this.#home, azimuth: -this.#home.azimuth };
    if (this.#keeps !== "whole") this.#keeps = null;
    this.forget();
  }

  get fits(): boolean {
    return this.#keeping === "whole" && this.#well(this.#fitted(this.#view.sight, false));
  }

  comeTo(part: THREE.Vector3[], seen?: (from: Sight[]) => number[]) {
    const { lens, fill } = this.#room();
    const close = (side: Side): Sight => {
      const next = fitted(part, side, lens, { x: PART.x * fill.x, y: PART.y * fill.y });
      return { ...next, span: Math.max(next.span, CLOSE) };
    };
    const next = seen ? this.#showing(close, seen) : close(this.#view.sight);
    const spot = this.#subject().spotAt(next.target, false);
    this.#byHand(() => {
      this.#chosen ||= next.azimuth !== this.#view.sight.azimuth;
      this.#moved({ ...next, target: this.#subject().whereIs(spot, true) }, TURN);
      [this.#keeps, this.#aimed] = [spot, true];
    });
  }

  navigate(action: CameraAction, step: boolean) {
    if (action.kind === "previous") this.#goBack();
    else this.#byHand(() => this.#go(action, step));
  }

  #go(action: CameraAction, step: boolean) {
    const view = this.#view;
    switch (action.kind) {
      case "orbit": {
        this.#chosen = true;
        const seconds = step ? STEP : 0;
        if (this.#keeping === "whole") return this.#look(this.#turnedInPlace(action), seconds, "whole");
        this.#aim();
        return this.#look(turned(view.sight, action.left, action.up), seconds);
      }
      case "pan": {
        const tall = fitted(this.#subject().extent(), view.sight, view.lens()).span;
        const { height } = view.panes()[0];
        const by = action.unit === "pixel" ? view.sight.span / height : PAN_STEP * Math.min(tall, view.sight.span);
        return this.#moved(this.#near(moved(view.sight, action.right * by, action.up * by)), step ? STEP : 0);
      }
      case "zoom":
        return this.#zoom(action, step ? (action.notch ? NOTCH : STEP) : 0);
      case "preset":
        return this.#from(PRESETS[action.preset]);
      case "side":
        return this.#from(action);
      case "frame":
        return this.#frame(false, view.sight, TURN);
      case "reset":
        return;
    }
  }

  #byHand(move: () => void) {
    const { sight } = this.#view;
    const left: Left | null =
      this.#still < STILL
        ? null
        : { sight, keeps: this.#keeping, framed: this.#framed, chosen: this.#chosen, aimed: this.#aimed };
    move();
    if (alike(sight, this.#view.sight)) return;
    if (left) this.#views = [...this.#views, left].slice(-VIEWS);
    this.#still = 0;
  }

  #goBack() {
    const left = this.#views.pop();
    if (!left) return;
    const { sight, keeps, framed, aimed } = left;
    if (keeps === "whole" && !this.#isWhole(this.#view.lens(), sight)) this.#frame(true, sight, TURN);
    else {
      const target = keeps === "whole" ? sight.target : this.#subject().whereIs(keeps, true);
      this.#look({ ...sight, target }, TURN, keeps);
      [this.#framed, this.#aimed] = [framed, aimed];
    }
    [this.#chosen, this.#still] = [left.chosen, 0];
  }

  tick(seconds: number) {
    const subject = this.#subject();
    const view = this.#view;
    this.#still = view.shown === view.sight ? this.#still + seconds : 0;
    const keeps = this.#own ? this.#keeping : null;
    const { arrived } = subject;
    if (keeps === "whole" || !keeps) {
      if (arrived === 1 || !keeps) view.widen(0);
      else {
        const [span, least] = [view.shown.span, spanFor(subject.skinDrawn(), view.shown, view.lens(), SNUG)];
        const soft = 0.24 * span * arrived * (1 - arrived);
        view.widen((span + least + Math.hypot(span - least, soft)) / 2);
      }
      return;
    }
    const at = subject.whereIs(keeps, true);
    const passed = this.#passing;
    this.#passing = arrived < 1;
    if (this.#passing || passed) return this.#look({ target: at });
    if (!subject.clip) return;
    const { sight } = view;
    const lens = view.lens();
    const [place] = seen([at], sight, lens);
    if (!place) return this.#look({ target: at });
    const [x, y] = [place[0] * lens.aspect, place[1]];
    const narrow = Math.min(lens.aspect, 1);
    const [off, calm, taut] = [Math.hypot(x, y), CALM * narrow, TAUT * narrow];
    if (off <= calm * 1.02) return;
    const kept = calm + (Math.min(off, taut) - calm) * Math.exp(-seconds / CATCH);
    const by = ((1 - kept / off) * sight.span) / 2;
    this.#look({ target: moved(sight, x * by, y * by).target });
  }

  get #own(): boolean {
    return this.#mine === this.#view.sight;
  }

  get #keeping(): "whole" | Spot {
    if (!this.#own || !this.#keeps) {
      this.#keeps = this.#isWhole() ? "whole" : this.#subject().spotAt(this.#view.sight.target);
      this.#mine = this.#view.sight;
    }
    return this.#keeps;
  }

  #well(next: Sight): boolean {
    const { target, span } = this.#view.sight;
    const aside = Math.hypot(next.target.x - target.x, next.target.z - target.z);
    return next.span > SMALL * span && aside < ASIDE * span;
  }

  #isWhole(lens = this.#view.lens(), sight = this.#view.sight): boolean {
    return spanFor(this.#subject().extent(), sight, lens, WHOLE) <= sight.span;
  }

  #room(): { lens: Lens; fill: Fill } {
    const [{ width, height }] = this.#view.panes();
    const share = (margin: number, size: number) => Math.max(1 - (2 * margin) / size, 0.6);
    return { lens: this.#view.lens(), fill: { x: share(this.#margins.x, width), y: share(this.#margins.y, height) } };
  }

  #look(to: Partial<Sight>, seconds = 0, keeps = this.#keeps) {
    this.#view.look(to, this.#flows() ? seconds : 0);
    [this.#mine, this.#keeps] = [this.#view.sight, keeps];
  }

  #moved(to: Sight, seconds: number) {
    this.#look(to, seconds, null);
    [this.#framed, this.#aimed] = [null, false];
  }

  #fitted(side: Side, turning: boolean): Sight {
    const { lens, fill } = this.#room();
    const [points, beside] = [this.#subject().extent(), this.#subject().equipment()];
    const alone = fitted(points, side, lens, fill, turning);
    const both = beside.length ? fitted([...points, ...beside], side, lens, fill, turning) : alone;
    return both.span <= BESIDE * alone.span ? both : alone;
  }

  #turnedInPlace({ left, up }: { left: number; up: number }): Sight {
    const { sight } = this.#view;
    const lens = this.#view.lens();
    const points = this.#subject().extent();
    const share = clamp(filled(points, sight, lens), SNUG.x, WHOLE.x);
    return turnedInPlace(points, sight, lens, [left, up], { x: share, y: share }, 2 * FARTHEST * lens.tan);
  }

  #frame(turning: boolean, side: Side, seconds = 0) {
    this.#look(this.#fitted(side, turning), seconds, "whole");
    [this.#framed, this.#aimed] = [{ turning }, true];
  }

  #telling(points: THREE.Vector3[]): Side {
    const { azimuth, elevation } = this.#home;
    const lens = this.#view.lens();
    const long = (turn: number) => {
      const at = seen(points, { target: new THREE.Vector3(), azimuth: azimuth + turn, elevation, span: 100 }, lens);
      const size = (i: 0 | 1) => {
        const along = at.flatMap((p) => (p ? [p[i] * (i ? 1 : lens.aspect)] : []));
        return Math.max(...along) - Math.min(...along);
      };
      return { turn, size: Math.hypot(size(0), size(1)) };
    };
    const forth = Math.sign(azimuth);
    const turns = Array.from({ length: 37 }, (_, i) => degToRad(Math.ceil(i / 2) * 5) * (i % 2 ? forth : -forth));
    const sides = turns.map(long);
    const most = Math.max(...sides.map((s) => s.size));
    const from = (turn: number) => ({ azimuth: azimuth + turn, elevation });
    const telling = sides.filter((s) => s.size >= LONG * most).map((s) => from(s.turn));
    return telling.find((side) => this.#subject().hiddenFrom(axesOf(side).out) < HIDDEN) ?? telling[0];
  }

  #showing(close: (side: Side) => Sight, seen: (from: Sight[]) => number[]): Sight {
    const { azimuth, elevation } = this.#view.sight;
    const level = clamp(elevation, -LEVEL, LEVEL);
    const turns = [0, 1, -1, 2, -2, 3, -3, 4].map((turn) => ({
      turn: Math.abs(turn),
      sight: close({ azimuth: azimuth + (turn * Math.PI) / 4, elevation: level }),
    }));
    if (level === elevation) turns.shift();
    const sides = [{ turn: 0, sight: close(this.#view.sight) }, ...turns];
    const counts = seen(sides.map((side) => side.sight));
    const shown = sides.map((side, i) => ({ ...side, area: counts[i] * side.sight.span ** 2 }));
    const best = Math.max(...shown.map((side) => side.area));
    if (shown[0].area >= HARDLY * best) return shown[0].sight;
    const enough = shown.filter((side) => side.area >= ENOUGH * best);
    return enough.sort((a, b) => a.turn - b.turn || b.area - a.area)[0].sight;
  }

  #widen() {
    const { sight } = this.#view;
    const span = spanFor(this.#subject().extent(), sight, this.#view.lens(), SNUG);
    if (span > sight.span) this.#look({ span }, 0, "whole");
  }

  #from({ azimuth, elevation }: { azimuth: number; elevation: number }) {
    this.#chosen = true;
    const { target } = this.#view.sight;
    const side = turned({ target, azimuth: degToRad(azimuth), elevation: degToRad(elevation), span: 1 }, 0, 0);
    if (this.#keeping === "whole") return this.#frame(false, side, TURN);
    this.#aim();
    this.#look({ azimuth: side.azimuth, elevation: side.elevation }, TURN);
  }

  #aim() {
    if (this.#aimed) return;
    const depth = this.#depthAt([0, 0]);
    if (depth !== null) {
      const next = deepened(this.#view.sight, this.#view.lens(), depth);
      this.#look(next, 0, this.#subject().spotAt(next.target));
    }
    this.#aimed = true;
  }

  #depthAt([x, y]: [number, number]): number | null {
    const { sight } = this.#view;
    const lens = this.#view.lens();
    const place = new THREE.Vector3(x * lens.aspect, y, 0);
    let best: { off: number; near: number } | null = null;
    for (const { line, near, thick } of this.#drawnLimbs(sight, lens)) {
      const share = line.closestPointToPointParameter(place, true);
      const off = Math.max(line.at(share, new THREE.Vector3()).distanceTo(place) - thick, 0);
      const depth = near[0] + (near[1] - near[0]) * share;
      if (!best || off < best.off || (off === best.off && depth > best.near)) best = { off, near: depth };
    }
    return best?.near ?? null;
  }

  #drawnLimbs(sight: Sight, lens: Lens) {
    return this.#subject()
      .limbs(true)
      .flatMap(({ from, to, thick }) => {
        const [a, b] = seen([from, to], sight, lens);
        if (!a || !b) return [];
        const flat = ([x, y]: [number, number, number]) => new THREE.Vector3(x * lens.aspect, y, 0);
        const near: [number, number] = [a[2], b[2]];
        const half = halfAt(sight, lens, (near[0] + near[1]) / 2);
        return [{ line: new THREE.Line3(flat(a), flat(b)), near, thick: thick / half }];
      });
  }

  #near(sight: Sight): Sight {
    const lens = this.#view.lens();
    const middle = new THREE.Vector3();
    for (let round = 0; round < 3; round++) {
      let best: { past: number; at: THREE.Vector3; half: number } | null = null;
      for (const { line, near, thick } of this.#drawnLimbs(sight, lens)) {
        const share = line.closestPointToPointParameter(middle, true);
        const at = line.at(share, new THREE.Vector3());
        const half = halfAt(sight, lens, near[0] + (near[1] - near[0]) * share);
        if (half < TOUCH * lens.tan) continue;
        const past = at.length() - FLESH * thick - LEASH * Math.min(lens.aspect, 1);
        if (!best || past < best.past) best = { past, at, half };
      }
      if (!best) break;
      if (best.past <= 1e-3) return sight;
      const by = (best.past / best.at.length()) * best.half;
      sight = moved(sight, best.at.x * by, best.at.y * by);
    }
    return { ...sight, target: this.#nearest(sight.target) };
  }

  #nearest(place: THREE.Vector3): THREE.Vector3 {
    const on = this.#subject()
      .limbs(true)
      .map(({ from, to }) => new THREE.Line3(from, to).closestPointToPoint(place, true, new THREE.Vector3()));
    return on.reduce((a, b) => (b.distanceTo(place) < a.distanceTo(place) ? b : a));
  }

  #zoom({ factor, at }: { factor: number; at?: { x: number; y: number } }, seconds: number) {
    const view = this.#view;
    const lens = view.lens();
    let { sight } = view;
    let place: [number, number] = [0, 0];
    if (at) {
      const { x, y, width, height } = view.pixel(at.x, at.y);
      place = [clamp((2 * x) / width - 1, -1, 1), clamp(1 - (2 * y) / height, -1, 1)];
    }
    const depth = factor > 1 ? this.#depthAt(place) : null;
    if (depth !== null) sight = deepened(sight, lens, depth);
    const span = clamp(sight.span / factor, 2 * NEAREST * lens.tan, 2 * FARTHEST * lens.tan);
    if (factor > 1 && span > sight.span) return;
    let next = zoomed(sight, lens, span, place);
    const points = this.#subject().extent();
    if (factor < 1 && spanFor(points, fitted(points, next, lens), lens, SNUG) <= span)
      next = centred(points, next, lens, SNUG);
    this.#moved(this.#near(next), seconds);
  }
}
