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

/** A bone with the flesh round it: the joint that carries it, its ends, and how far the skin is from it at most. */
export interface Limb {
  joint: number;
  from: THREE.Vector3;
  to: THREE.Vector3;
  thick: number;
}

/** A place on the body, as a joint carries it. */
export interface Spot {
  joint: number;
  offset: THREE.Vector3;
}

/** What the framing asks of the figure shown. */
export interface Subject {
  /** The points of its skin that stick out farthest, as it stands or over the whole clip shown. */
  extent(): THREE.Vector3[];
  /** The corners of the equipment it is on; none without. */
  equipment(): THREE.Vector3[];
  /** How much of it that equipment hides from whoever looks from `out` (0 to 1). */
  hiddenFrom(out: THREE.Vector3): number;
  /** Its bones as it is `drawn`, on the way to its pose too. */
  limbs(drawn: boolean): Limb[];
  /** Points all over its skin as it is drawn. */
  skinDrawn(): THREE.Vector3[];
  /** A place as the nearest bone carries it, of the figure as it is `drawn`, or as it stands. */
  spotAt(place: THREE.Vector3, drawn?: boolean): Spot;
  whereIs(spot: Spot, drawn?: boolean): THREE.Vector3;
  /** The share of the way to its pose that is behind it; 1 while it stands. */
  readonly arrived: number;
  /** It plays a clip, or shows a moment of one. */
  readonly clip: string | null;
}

/** A view as it was left by hand: its sight, what it kept in the picture, and what else the framing knew of it. */
interface Left {
  sight: Sight;
  keeps: "whole" | Spot;
  framed: { turning: boolean } | null;
  chosen: boolean;
  aimed: boolean;
}

const { clamp, degToRad } = THREE.MathUtils;
const WHOLE: Fill = { x: 1.03, y: 1.03 }; // a figure cut by no more than this counts as whole
const SNUG: Fill = { x: 0.97, y: 0.97 }; // what keeps it whole while it is turned round
const PART: Fill = { x: 0.62, y: 0.62 }; // how much of a pane a part looked at fills
const CLOSE = 0.32; // metres a part is shown in at least, so that what is round it can be told
const HARDLY = 0.55; // a side that shows less of a part than this share of what the best one round the figure does is left
const ENOUGH = 0.7; // for the nearest one that shows this share of it
const LEVEL = degToRad(30); // the sides round the figure are looked from no higher and no lower than this
const LONG = 0.8; // how long a figure has to look from a side, of the most it does from any, for that side to show it
const HIDDEN = 0.1; // how much of a figure its equipment may hide from the side that shows it
const BESIDE = 1.25; // times the span its figure takes, up to which the equipment is in the picture too
const SMALL = 0.55; // a figure that needs less than this of the span shown is framed anew
const ASIDE = 0.22; // and one whose middle is off by more than this of it
const LEASH = 0.7; // how far from the middle of a pane the nearest bone may be, of the way to its nearest edge,
const FLESH = 0.6; // and of how thick the flesh round it is at most, as it is not that thick all round;
const TOUCH = 0.1; // one nearer to the camera than so many metres does not count: the camera is in the flesh round it
const CALM = 0.3; // of that way, a place looked at may move about before the view goes with it
const TAUT = 0.6; // and no farther than this before the view is dragged along
const CATCH = 0.18; // seconds in which most of what is between the two is made up
/** Seconds a glide of the view takes: back to the start, to another side, by a step of a key or a button, by a notch. */
const HOMEWARD = 0.6;
const TURN = 0.5;
const STEP = 0.2;
const NOTCH = 0.16;
/** Seconds the view takes to where it holds a figure whole that was posed out of it. */
const HOLD = 0.35;
const STILL = 0.4; // seconds a view stands still before a move by hand is a new one, and leaves it to be gone back to
const VIEWS = 20; // so many are kept

/**
 * What the view keeps in the picture (docs/adr/viewer-camera.md). A view that shows the whole figure goes on showing it
 * whole, whatever it does next: another pose, a clip from end to end, a turn, a window of another shape. One that came
 * closer keeps the place on the body it looks at, and goes with it. However it is moved, some part of the body stays near
 * the middle. A sight set from outside, by a state or a tool, is left as it is until it is moved by hand.
 */
export class Framing {
  /** Pixels at the edges of a pane that the figure keeps clear of, for the tools that lie over the stage there. */
  #margins = { x: 60, y: 48 };
  readonly #view: View;
  readonly #subject: () => Subject;
  readonly #flows: () => boolean; // whether a glide is wanted: else the view is there at once
  #mine: Sight | null = null; // the sight it chose last
  #keeps: "whole" | Spot | null = null; // what it keeps there; null where that has yet to be read off the sight
  #framed: { turning: boolean } | null = null; // how it framed the whole figure, until the view is moved by hand
  #home = HOME; // the side the view starts from, or its mirror image
  #chosen = false; // the side was chosen by hand, and stays from one pose to the next
  #aimed = false; // the target is as deep in the picture as the body there
  #passing = false; // the figure was on its way to its pose in the last frame
  #views: Left[] = []; // the views left by hand, the last one last
  #still = 0; // seconds the view has stood where it was moved to by hand

  constructor(view: View, subject: () => Subject, flows: () => boolean) {
    this.#view = view;
    this.#subject = subject;
    this.#flows = flows;
  }

  /** The tools over the stage take another room at its edges. */
  setMargins(margins: { x: number; y: number }) {
    if (margins.x === this.#margins.x && margins.y === this.#margins.y) return;
    this.#margins = margins;
    if (this.#framed && this.#own) this.#frame(this.#framed.turning, this.#view.sight);
  }

  /** The starting view of the whole figure, or its mirror image. */
  reset(mirrored = false) {
    this.#byHand(() => {
      this.#home = { ...HOME, azimuth: mirrored ? -HOME.azimuth : HOME.azimuth };
      this.#chosen = false;
      this.#frame(true, this.#telling(this.#subject().extent()), HOMEWARD);
    });
  }

  /** Whether there is a view to go back to ("previous"). */
  get goesBack(): boolean {
    return this.#views.length > 0;
  }

  /** No view to go back to from here on; the one there is now will be one, also where it is left at once. */
  forget() {
    [this.#views, this.#still] = [[], STILL];
  }

  /**
   * `change` what the figure shows, which tells how many seconds it takes on its way there. A view of the whole figure
   * goes along where it would cut it, show it small or at the side, or hardly tell its shape, and stays where it is
   * else; a closer one goes with the place it looks at.
   */
  follow(change: () => number) {
    const whole = this.#isWhole();
    const spot = whole ? null : this.#subject().spotAt(this.#view.sight.target);
    const seconds = change();
    if (spot) {
      this.#keeps = spot;
      this.#look(seconds ? {} : { target: this.#subject().whereIs(spot) }); // on its way it is followed (`tick`)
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

  /** An own pose was bent: where the view showed the whole figure, it goes back until it does again. */
  hold() {
    if (this.#keeping !== "whole") return;
    if (spanFor(this.#subject().extent(), this.#view.sight, this.#view.lens(), SNUG) > this.#view.sight.span)
      this.#frame(true, this.#view.sight, HOLD);
  }

  /** The stage or its panes have another shape than `before`: a figure that was whole is whole again. */
  reshaped(before: Lens) {
    if (this.#framed && this.#own) this.#frame(this.#framed.turning, this.#view.sight);
    else if (this.#isWhole(before)) this.#widen();
  }

  /** The view goes to the other side of the plane between the body's sides, as the figure does. */
  across() {
    const { target, azimuth } = this.#view.sight;
    const own = this.#own;
    this.#view.arrive();
    this.#view.look({ azimuth: -azimuth, target: new THREE.Vector3(-target.x, target.y, target.z) });
    if (own) this.#mine = this.#view.sight;
    this.#home = { ...this.#home, azimuth: -this.#home.azimuth };
    if (this.#keeps !== "whole") this.#keeps = null; // a place on one side is another one on the other
    this.forget();
  }

  /** Whether the whole figure is in the picture already, about as "frame" would show it. */
  get fits(): boolean {
    return this.#keeping === "whole" && this.#well(this.#fitted(this.#view.sight, false));
  }

  /**
   * Close to a part of the figure, by points round it as the figure stands. The side stays, unless `seen` tells how much
   * is seen of the part from each of some sights: then the view turns where this side hardly shows it.
   */
  comeTo(part: THREE.Vector3[], seen?: (from: Sight[]) => number[]) {
    const { lens, fill } = this.#room();
    const close = (side: Side): Sight => {
      const next = fitted(part, side, lens, { x: PART.x * fill.x, y: PART.y * fill.y });
      return { ...next, span: Math.max(next.span, CLOSE) };
    };
    const next = seen ? this.#showing(close, seen) : close(this.#view.sight);
    // the part is where the figure stands, which may still be on its way there: the view goes to it, and along with it
    const spot = this.#subject().spotAt(next.target, false);
    this.#byHand(() => {
      this.#chosen ||= next.azimuth !== this.#view.sight.azimuth;
      this.#moved({ ...next, target: this.#subject().whereIs(spot, true) }, TURN);
      [this.#keeps, this.#aimed] = [spot, true];
    });
  }

  /** Move the view as asked, gliding there where it is a `step` and not a share of a movement. */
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
        // a key's step: a share of the figure, at most of the height in view, so that a close-up keeps its place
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
        return; // the viewer's (`reset`), which knows the side shown
    }
  }

  // A move by hand. The view it leaves is kept where it stood still, so that one drag, one turn of the wheel or one key
  // held is one step back; a move that changes nothing leaves nothing.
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

  // The view left last, by what it looks at: where the figure has another pose since, or the stage another shape, the same
  // place on the body, or all of it, from the same side.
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

  /** A frame of a figure that moves, `seconds` after the last one. */
  tick(seconds: number) {
    const subject = this.#subject();
    const view = this.#view;
    this.#still = view.shown === view.sight ? this.#still + seconds : 0;
    const keeps = this.#own ? this.#keeping : null;
    const { arrived } = subject;
    if (keeps === "whole" || !keeps) {
      // between two poses a body may reach farther than in either: the picture gives way for as long as it does
      if (arrived === 1 || !keeps) view.widen(0);
      else {
        const [span, least] = [view.shown.span, spanFor(subject.skinDrawn(), view.shown, view.lens(), SNUG)];
        const soft = 0.24 * span * arrived * (1 - arrived);
        view.widen((span + least + Math.hypot(span - least, soft)) / 2);
      }
      return;
    }
    const at = subject.whereIs(keeps, true);
    const passed = this.#passing; // it has arrived since the last frame: the view has this last bit to go
    this.#passing = arrived < 1;
    if (this.#passing || passed) return this.#look({ target: at });
    if (!subject.clip) return;
    // in a clip the place may move about in the middle of the picture, and takes the view along beyond that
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

  // ---- internals

  // The sight is the one it chose last.
  get #own(): boolean {
    return this.#mine === this.#view.sight;
  }

  // What it keeps in the picture: read off the sight where that was moved by hand, or set from outside.
  get #keeping(): "whole" | Spot {
    if (!this.#own || !this.#keeps) {
      this.#keeps = this.#isWhole() ? "whole" : this.#subject().spotAt(this.#view.sight.target);
      this.#mine = this.#view.sight;
    }
    return this.#keeps;
  }

  // Whether the figure is about as large in the picture as `next` would show it, and about where.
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

  // Its own choice of a sight, which keeps what the one before kept unless told otherwise.
  #look(to: Partial<Sight>, seconds = 0, keeps = this.#keeps) {
    this.#view.look(to, this.#flows() ? seconds : 0);
    [this.#mine, this.#keeps] = [this.#view.sight, keeps];
  }

  // A sight chosen by hand: what it keeps is read off it when that is asked.
  #moved(to: Sight, seconds: number) {
    this.#look(to, seconds, null);
    [this.#framed, this.#aimed] = [null, false];
  }

  // The whole figure from a side, far enough to turn it there too or just so that it fits, with what it is on where that
  // takes little more room.
  #fitted(side: Side, turning: boolean): Sight {
    const { lens, fill } = this.#room();
    const [points, beside] = [this.#subject().extent(), this.#subject().equipment()];
    const alone = fitted(points, side, lens, fill, turning);
    const both = beside.length ? fitted([...points, ...beside], side, lens, fill, turning) : alone;
    return both.span <= BESIDE * alone.span ? both : alone;
  }

  // The whole figure turned about its own middle. One that is nearer to an edge than a turn lets it comes no nearer, or it
  // would shrink as the turn begins.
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

  // The side that shows a figure at length: the starting one, turned no more than it takes. One that lies or is on its
  // hands and feet would be seen from its head or its feet there, and one before a wall not at all.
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

  // Of a part's sights from eight sides round the figure the one from the nearest that shows it, by how much is `seen` of
  // it from each; the one from the side there is, unless that shows much less.
  #showing(close: (side: Side) => Sight, seen: (from: Sight[]) => number[]): Sight {
    const { azimuth, elevation } = this.#view.sight;
    const level = clamp(elevation, -LEVEL, LEVEL);
    const turns = [0, 1, -1, 2, -2, 3, -3, 4].map((turn) => ({
      turn: Math.abs(turn),
      sight: close({ azimuth: azimuth + (turn * Math.PI) / 4, elevation: level }),
    }));
    if (level === elevation) turns.shift(); // the side there is, but from high above or below
    const sides = [{ turn: 0, sight: close(this.#view.sight) }, ...turns];
    const counts = seen(sides.map((side) => side.sight));
    const shown = sides.map((side, i) => ({ ...side, area: counts[i] * side.sight.span ** 2 })); // each as close as it goes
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

  // From another side: the whole figure, fitted, or round the place looked at, as close as before.
  #from({ azimuth, elevation }: { azimuth: number; elevation: number }) {
    this.#chosen = true;
    const { target } = this.#view.sight;
    const side = turned({ target, azimuth: degToRad(azimuth), elevation: degToRad(elevation), span: 1 }, 0, 0);
    if (this.#keeping === "whole") return this.#frame(false, side, TURN);
    this.#aim();
    this.#look({ azimuth: side.azimuth, elevation: side.elevation }, TURN);
  }

  // The target as deep in the picture as the body in its middle, which an orbit then turns about; nothing moves by it.
  #aim() {
    if (this.#aimed) return;
    const depth = this.#depthAt([0, 0]);
    if (depth !== null) {
      const next = deepened(this.#view.sight, this.#view.lens(), depth);
      this.#look(next, 0, this.#subject().spotAt(next.target)); // the place it looks at from here on
    }
    this.#aimed = true;
  }

  // How much nearer to the camera than the target the body is at a place of the pane: the bone there, its flesh round
  // it, the nearest where there are several; beside the body the bone that passes closest. Null where none is before the
  // camera.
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

  // The bones as they lie in a pane, in halves of its height from its middle, with how near the ends are.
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

  // A sight moved back to where some bone is near its middle, if none is; onto the nearest one where that does not do,
  // as with none before the camera.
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

  // The place on a bone that is nearest to another place.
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
    // closer to the body under the pointer, not to a place in front of it or behind
    const depth = factor > 1 ? this.#depthAt(place) : null;
    if (depth !== null) sight = deepened(sight, lens, depth);
    const span = clamp(sight.span / factor, 2 * NEAREST * lens.tan, 2 * FARTHEST * lens.tan);
    if (factor > 1 && span > sight.span) return; // as close as it gets: the limit would take it back
    let next = zoomed(sight, lens, span, place);
    // back to where the whole figure has room: whole again
    const points = this.#subject().extent();
    if (factor < 1 && spanFor(points, fitted(points, next, lens), lens, SNUG) <= span)
      next = centred(points, next, lens, SNUG);
    this.#moved(this.#near(next), seconds);
  }
}
