import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import type { Meta, Vec3 } from "../engine/meta";
import { type Sight, axesOf, seen } from "../engine/sight";
import { examples, meta, running, stubBrowser, surfaces, viewer } from "./harness";

// What the view keeps in the picture (framing.ts), with the figure the metadata describes on stages of several shapes.
stubBrowser();

const STAGES: [name: string, size: [number, number]][] = [
  ["a wide window", [1080, 900]],
  ["a low one", [900, 420]],
  ["a phone", [390, 606]],
  ["a phone over a sheet", [390, 260]],
];

describe.skipIf(!meta)("the figure in the picture", () => {
  if (!meta) return; // the body of a skipped block runs too
  const m = meta;
  const poses = Object.keys(m.poses);
  const framed = (size: [number, number] = [1080, 900], more: Parameters<typeof viewer>[3] = {}) => {
    const setups = new Map(Object.keys(m.setups).map((name) => [name, new THREE.Group()]));
    return viewer(m, "full", setups, { size, ...more });
  };
  /** The place on the body in the middle of the picture, and how far off the nearest bone is, in halves of the pane. */
  const nearest = ({ v, view }: ReturnType<typeof framed>, sight: Sight = view.sight) => {
    const lens = view.lens();
    const line = new THREE.Line3();
    const ends = (p: [number, number, number]) => new THREE.Vector3(p[0] * lens.aspect, p[1], 0);
    return Math.min(
      ...v.figure.limbs().flatMap(({ from, to }) => {
        const [a, b] = seen([from, to], sight, lens);
        if (!a || !b) return [];
        return [
          line.set(ends(a), ends(b)).closestPointToPoint(new THREE.Vector3(), true, new THREE.Vector3()).length(),
        ];
      }),
    );
  };

  describe.each(STAGES)("on %s", (_, size) => {
    it("is whole in every pose, from one to the next", () => {
      const w = framed(size);
      for (const pose of [...poses, ...[...poses].reverse()]) {
        w.v.selectPose(pose);
        expect(w.whole(), pose).toBe(true);
      }
    });

    it("is whole over a clip, and stays so as it is turned round and the stage changes its shape", () => {
      const w = framed(size);
      w.v.selectClip("turn");
      expect(w.whole()).toBe(true);
      w.v.selectPose("side_split");
      for (let i = 0; i < 24; i++) {
        w.v.navigate({ kind: "orbit", left: 0.27, up: i < 12 ? 0.1 : -0.15 }, false);
        expect(w.whole(), `turn ${i}`).toBe(true);
      }
      Object.assign(w.canvas, { clientWidth: 300, clientHeight: 500 });
      w.view.resize();
      expect(w.whole()).toBe(true);
    });
  });

  describe.skipIf(!examples || !surfaces)("moved aside", () => {
    const posed = { motion: examples!, surface: (name: string) => surfaces![name] };

    it.each(["stand", "plank", "handstand", "squat"])("turns in place and stays whole: %s", (name) => {
      const { v, view, whole } = framed([1080, 900], posed);
      if (name === "squat") {
        v.maker.makeClip(name);
        void v.selectClip(`making/${name}`);
      } else v.selectPose(name);
      const pan = (by: number) => v.navigate({ kind: "pan", right: 5 * by, up: by, unit: "pixel" }, false);
      for (let i = 0; i < 200 && whole(); i++) pan(2);
      pan(-2);
      const points = v.figure.extent();
      const middle = () =>
        view.project([new THREE.Box3().setFromPoints(points).getCenter(new THREE.Vector3())])[0].map((x) => x / 900);
      const [x, y] = middle();
      expect([Math.abs(x - 0.6) > 0.05, whole()]).toEqual([true, true]);

      const at = view.project(points);
      v.navigate({ kind: "orbit", left: 0.01, up: 0 }, false); // no jump as the turn begins at the edge of the picture
      view.project(points).forEach((p, i) => expect(Math.hypot(p[0] - at[i][0], p[1] - at[i][1])).toBeLessThan(8));
      for (let i = 0; i < 24; i++) {
        v.navigate({ kind: "orbit", left: THREE.MathUtils.degToRad(15), up: i < 12 ? 0.05 : -0.05 }, false);
        const now = middle();
        expect(Math.hypot(now[0] - x, now[1] - y), `turn ${i}`).toBeLessThan(0.01);
        expect(whole(), `turn ${i}`).toBe(true);
      }
    });
  });

  it("is shown large: no pose takes less than half of the picture", () => {
    const w = framed();
    for (const pose of poses) {
      w.v.selectPose(pose);
      const at = seen(w.v.figure.extent(), w.view.sight, w.view.lens()).map((p) => p!);
      const size = [0, 1].map((i) => Math.max(...at.map((p) => p[i])) - Math.min(...at.map((p) => p[i])));
      expect(Math.max(...size), pose).toBeGreaterThan(1);
    }
  });

  it("stays where it is from one pose to a like one, and shows a lying one from its side", () => {
    const { v, view } = framed();
    v.selectPose("stand");
    const { sight } = view;
    v.selectPose("side_bend_left");
    expect(view.sight).toEqual(sight);
    v.selectPose("plank");
    expect(view.sight.azimuth).toBeGreaterThan(sight.azimuth + 0.4);
    v.selectPose("stand");
    expect(view.sight.azimuth).toBeCloseTo(sight.azimuth);
  });

  it("shows one before a wall from beside it, and through the wall where the view is taken behind that", () => {
    const wall = { ...m.setups.wall.props![0], at: [0, 1.2, 0.8] as Vec3 }; // before the figure, which else leans on it
    const own: Meta = { ...m, setups: { wall: { ...m.setups.wall, props: [wall] } } };
    const { v, view } = viewer(own, "full", new Map([["wall", new THREE.Group()]]));
    const hidden = () => v.figure.hiddenFrom(axesOf(view.sight).out);
    const seenOf = () => (v.render(), v.figure.materials.of(wall.finish!).opacity);
    v.selectPose("wall_sit");
    expect([hidden() < 0.1, seenOf()]).toEqual([true, 1]);
    v.navigate({ kind: "preset", preset: "front" });
    expect([hidden() > 0.9, seenOf() < 0.2]).toEqual([true, true]);
    const { full } = v.figure.pickers;
    vi.spyOn(full!, "cell").mockImplementation(() =>
      v.figure.setups.get("wall")!.visible ? null : m.structures[0].cell,
    );
    v.click(0, 0); // the pointer reaches through it
    expect(v.highlight.size).toBe(1);
    v.setUiVisible(false); // the pictures of the checks show what is there
    expect(seenOf()).toBe(1);
  });

  it("measures the room of a pose once, and anew with the next one, its other side and an edit of it", () => {
    const { v } = framed();
    const room = () => v.figure.extent();
    let last = room();
    v.navigate({ kind: "orbit", left: 1, up: 0 });
    expect(room()).toBe(last);
    for (const change of [
      () => v.selectPose("side_bend_left"),
      () => v.setOtherSide(true),
      () => v.figure.own.start({ upper_arm_r: { flexion: 40 } }, [0, 0, 0]),
      () => v.figure.own.setAngle("upper_arm_r", "flexion", 90),
    ]) {
      change();
      expect(room()).not.toEqual(last);
      last = room();
    }
  });

  it("keeps clear of the tools at the edges, as these take more room or less", () => {
    const { v, view, whole } = framed();
    v.setMargins(20, 20);
    const { span } = view.sight;
    v.setMargins(20, 200);
    expect(view.sight.span).toBeGreaterThan(1.3 * span);
    v.setMargins(20, 20);
    expect([view.sight.span, whole()]).toEqual([span, true]);
  });

  it("keeps the side it was turned to by hand", () => {
    const { v, view, whole } = framed();
    v.navigate({ kind: "preset", preset: "back" });
    v.selectPose("plank");
    expect([view.sight.azimuth, whole()]).toEqual([expect.closeTo(Math.PI), true]);
    v.navigate({ kind: "reset" });
    expect(view.sight.azimuth).toBeLessThan(1.5);
  });

  describe("looked at closely", () => {
    /** Close to a joint, in the middle of the picture. */
    const closeTo = (joint: string) => {
      const w = framed();
      const at = w.v.figure.world().position[w.v.figure.rig.index.get(joint)!];
      w.v.setState({
        camera: { type: "perspective", position: [at.x, at.y, at.z + 0.9], target: at.toArray(), fov: 35 },
      });
      w.v.navigate({ kind: "orbit", left: 0.01, up: 0 });
      return w;
    };
    const off = ({ v, view }: ReturnType<typeof framed>, joint: string) => {
      const [p] = seen([v.figure.world().position[v.figure.rig.index.get(joint)!]], view.sight, view.lens());
      return Math.hypot(p![0], p![1]);
    };

    it.each(["shin_r", "head", "hand_l"])("goes with the %s from pose to pose, as close as before", (joint) => {
      const w = closeTo(joint);
      const { span } = w.view.sight;
      for (const pose of ["handstand", "plank", "human_flag", "squat_bottom", "supine_rest"]) {
        w.v.selectPose(pose);
        expect(off(w, joint), pose).toBeLessThan(0.05);
        expect(w.view.sight.span).toBeCloseTo(span);
      }
    });

    it("turns about what is in the middle, and looks from another side as close as before", () => {
      const w = closeTo("forearm_r");
      const { span } = w.view.sight;
      w.v.navigate({ kind: "preset", preset: "right" });
      expect(off(w, "forearm_r")).toBeLessThan(0.1);
      expect(w.view.sight.span).toBeCloseTo(span, 1);
    });

    it("goes with what it was turned about in a clip, not with what lay behind that", () => {
      const w = framed();
      const { v } = w;
      const frame = running(w);
      void v.selectClip("turn");
      frame(20, 60);
      const { x, y, z } = v.figure.world().position[v.figure.rig.index.get("head")!];
      const [position, target] = [1, -0.4].map((far) => [x, y, z + far] as Vec3); // it looks past the head, at the wall
      void v.setState({ camera: { type: "perspective", position, target, fov: 35 } });
      v.navigate({ kind: "zoom", factor: 0.99 }, false);
      v.navigate({ kind: "orbit", left: 1.3, up: 0 }, false);
      expect(off(w, "head")).toBeLessThan(0.2);
      for (let i = 0; i < 20; i++) {
        frame();
        expect(off(w, "head"), `frame ${i}`).toBeLessThan(0.4);
      }
    });

    it("is never lost: some bone stays near the middle, however the view is moved", () => {
      const w = framed();
      for (const [right, up] of [
        [1, 0],
        [-1, 0.2],
        [0, 1],
        [0.4, -1],
      ])
        // prettier-ignore
        for (let i = 0; i < 40; i++) {
          w.v.navigate({ kind: "pan", right: right * 90, up: up * 90, unit: "pixel" }, false);
          expect(nearest(w)).toBeLessThan(0.95);
        }
      for (let i = 0; i < 30; i++) {
        w.v.navigate({ kind: "zoom", factor: 1.3, at: { x: 20, y: 20 } }, false); // into the empty corner
        expect(nearest(w)).toBeLessThan(1.5); // a bone or the flesh round it
      }
      expect(w.view.sight.span).toBeLessThan(0.2);
      for (let i = 0; i < 40; i++) w.v.navigate({ kind: "zoom", factor: 0.8, at: { x: 1000, y: 800 } }, false);
      expect(w.whole()).toBe(true); // out again: all of it
    });

    it("finds the body again from any camera a state has set, once it is moved by hand", () => {
      const w = framed();
      const { v } = w;
      let seed = 7; // as good as chance, and the same in every run
      const some = (most: number) => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 2 * most;
      const cameras = v.figure.limbs().map(({ from }) => {
        const position = from.toArray().map((x) => x + some(0.3)) as Vec3; // close to the body or in it, looking anywhere
        return [position, position.map((x) => x + some(2)) as Vec3];
      });
      const within: Vec3[] = [[-0.065, 0.905, 0.227], [-0.127, 1.521, 2.247]]; // prettier-ignore
      for (const [position, target] of [within, ...cameras]) {
        v.setState({ camera: { type: "perspective", position, target, fov: 35 } });
        v.navigate({ kind: "pan", right: 1, up: 0, unit: "pixel" }, false);
        expect(nearest(w), `${position} to ${target}`).toBeLessThan(5); // a bone, or the flesh round one this close
      }
    });

    it("gives way at the edge of the picture as far as it is pulled, also close before the camera", () => {
      const { v, view } = framed();
      const hand = v.figure.world().position[v.figure.rig.index.get("hand_l")!].clone();
      const [position, target] = [0.4, -2.6].map((z) => [hand.x, hand.y, hand.z + z] as Vec3); // past the hand, at the wall
      v.setState({ camera: { type: "perspective", position, target, fov: 35 } });
      let last = 0;
      for (let i = 0; i < 30; i++) {
        v.navigate({ kind: "pan", right: 40, up: 0, unit: "pixel" }, false);
        const [at] = seen([hand], view.sight, view.lens());
        expect(at![0]).toBeLessThan(last + 0.05); // to the left, and never back to the middle at one go
        last = at![0];
      }
      expect(last).toBeGreaterThan(-1.2);
    });

    it("never steps back as it comes closer, however close it is", () => {
      const { v, view } = framed();
      const camera = () => new THREE.Vector3(...view.camera().position);
      let seed = 3; // as good as chance, and the same in every run
      const some = (from: number, to: number) =>
        from + (to - from) * ((seed = (seed * 16807) % 2147483647) / 2147483647);
      for (const pose of ["stand", "squat_bottom", "plank"]) {
        v.selectPose(pose);
        v.navigate({ kind: "reset" }, false);
        for (let i = 0; i < 150; i++) {
          const [was, { out }] = [camera(), axesOf(view.sight)];
          const at = { x: some(300, 780), y: some(200, 700) };
          v.navigate({ kind: "zoom", factor: 1.15, at }, false);
          expect(camera().sub(was).dot(out), `${pose} ${i}`).toBeLessThan(1e-6);
        }
      }
    });

    it("zooms to the depth of the body under the pointer, not to the plane behind it", () => {
      const w = framed();
      w.v.selectPose("plank");
      const { v, view } = w;
      v.navigate({ kind: "preset", preset: "front" });
      const head = v.figure.world().position[v.figure.rig.index.get("head")!];
      const [[x, y]] = view.project([head]);
      for (let i = 0; i < 9; i++) v.navigate({ kind: "zoom", factor: 1.2, at: { x, y } }, false);
      const { out } = axesOf(view.sight);
      expect(Math.abs(head.clone().sub(view.sight.target).dot(out))).toBeLessThan(0.15);
      const [after] = view.project([head]);
      expect(Math.hypot(after[0] - x, after[1] - y)).toBeLessThan(12); // and it stays under the pointer
    });
  });

  describe("come close to by name", () => {
    const cell = m.structures[0].cell;
    /** Close to a part as large from every side, of which `seen` tells how much is seen from a direction. */
    const close = (seen: (out: THREE.Vector3) => number, before = (_: ReturnType<typeof framed>["v"]) => {}) => {
      const w = framed();
      const corners = [-0.05, 0.05].map((x) => new THREE.Vector3(x, 1.2 + x, x));
      vi.spyOn(w.v.figure, "cornersOf").mockReturnValue(corners);
      w.pickers.full.count = vi.fn((_, cameras: THREE.Camera[]) =>
        cameras.map((camera) => seen(camera.getWorldDirection(new THREE.Vector3()).negate())),
      );
      before(w.v);
      const was = w.view.sight;
      w.v.comeTo([cell], true);
      const { azimuth, elevation, span } = w.view.sight;
      const turned = Math.round(THREE.MathUtils.radToDeg(azimuth - was.azimuth));
      expect([span < 0.5, w.v.highlight]).toEqual([true, new Set([cell])]);
      return { ...w, turned, elevation: THREE.MathUtils.radToDeg(elevation), kept: elevation === was.elevation };
    };
    const behind = ({ z }: THREE.Vector3) => 100 * Math.max(-z, 0);

    it("turns by as little as shows it, where this side does not", () => {
      const { turned, kept, v } = close(behind);
      expect([turned, kept]).toEqual([135, true]);
      expect(v.viewNote).toMatchObject({ text: "viewFrom", side: "sideBackLeft" });
      expect(close(({ x }) => 100 * Math.max(-x, 0)).turned).toBe(-90); // the shorter way round
    });

    it("stays where half of the most is seen already, or nothing from any side", () => {
      expect(close(({ z }) => (z > 0 ? 6 : 10)).turned).toBe(0);
      expect(close(({ z }) => (z > 0 ? 5 : 10)).turned).not.toBe(0);
      const none = close(() => 0);
      expect([none.turned, none.v.viewNote!.text]).toEqual([0, "framedPart"]);
    });

    it("comes down from straight above to the sides round the figure", () => {
      const above = (v: ReturnType<typeof framed>["v"]) => v.navigate({ kind: "preset", preset: "top" });
      const { turned, elevation } = close(behind, above);
      expect([Math.abs(turned), elevation]).toEqual([135, expect.closeTo(30)]);
      expect(close(({ y }) => 100 * y, above).elevation).toBeGreaterThan(89); // it is seen from there
    });

    it("keeps the side for what is pointed at, from pose to pose the one it turned to", () => {
      const { v, view, pickers } = close(behind);
      v.navigate({ kind: "frame" });
      v.selectPose("side_bend_left");
      expect(THREE.MathUtils.radToDeg(view.sight.azimuth)).toBeCloseTo(151, 0);
      const { azimuth } = view.sight;
      vi.mocked(pickers.full.count).mockClear();
      v.comeTo([cell]);
      expect([view.sight.azimuth, vi.mocked(pickers.full.count).mock.calls.length]).toEqual([azimuth, 0]);
    });
  });

  describe("gone back to", () => {
    /** With its frames drawn; `rest`: until the view has come to a stand, and stood a while. */
    const live = () => {
      const w = framed();
      const frame = running(w);
      const rest = () => frame(20, 60);
      rest();
      return { ...w, frame, rest };
    };
    const { radToDeg } = THREE.MathUtils;

    it("is each view before a move by hand, one after the other, however many events made the move", () => {
      const { v, view, frame, rest } = live();
      const notch = { kind: "zoom", factor: 1.16, at: { x: 500, y: 300 }, notch: true } as const;
      const moves: [times: number, move: () => void][] = [
        [1, () => v.navigate({ kind: "preset", preset: "back" })],
        [10, () => (v.navigate(notch, false, true), frame(20, 8))],
        [40, () => (v.navigate({ kind: "orbit", left: 0.02, up: 0.01 }, false), frame())],
        [1, () => v.navigate({ kind: "preset", preset: "left" })],
        [20, () => (v.navigate({ kind: "pan", right: 3, up: 1, unit: "pixel" }, false), frame())],
      ];
      const views: Sight[] = [];
      for (const [times, move] of moves) {
        views.push(view.sight);
        for (let i = 0; i < times; i++) move();
        rest();
      }
      for (const was of views.reverse()) {
        expect(v.goesBack).toBe(true);
        v.navigate({ kind: "previous" });
        expect(view.shown).not.toBe(view.sight); // it glides
        rest();
        const { azimuth, elevation, span, target } = view.shown;
        const off = [azimuth - was.azimuth, elevation - was.elevation].map((angle) => Math.abs(radToDeg(angle)));
        expect(Math.max(...off)).toBeLessThan(0.1);
        expect(Math.max(Math.abs(span / was.span - 1), target.distanceTo(was.target) / span)).toBeLessThan(0.01);
      }
      const { sight } = view;
      v.navigate({ kind: "previous" });
      rest();
      expect([view.sight, v.goesBack, v.viewNote!.text]).toEqual([sight, false, "noViewBefore"]);
    });

    it("looks at the same place on the body where that has another pose, and at all of it where it did", () => {
      const { v, view, whole, rest } = live();
      const shin = () => v.figure.world().position[v.figure.rig.index.get("shin_r")!];
      const { x, y, z } = shin();
      void v.setState({ camera: { type: "perspective", position: [x + 0.3, y, z + 0.9], target: [x, y, z], fov: 35 } });
      rest();
      const { sight: close } = view;
      v.navigate({ kind: "preset", preset: "back" });
      rest();
      v.selectPose("handstand");
      rest();
      v.navigate({ kind: "previous" });
      rest();
      const [at] = seen([shin()], view.sight, view.lens());
      expect(Math.hypot(at![0] * view.lens().aspect, at![1])).toBeLessThan(0.1); // in halves of the picture's height
      expect(view.sight).toMatchObject({ azimuth: expect.closeTo(close.azimuth), span: expect.closeTo(close.span) });

      v.navigate({ kind: "frame" });
      v.navigate({ kind: "preset", preset: "left" });
      rest();
      v.navigate({ kind: "zoom", factor: 4 });
      rest();
      expect(whole()).toBe(false);
      v.selectPose("side_split");
      v.navigate({ kind: "previous" });
      rest();
      expect([whole(), view.sight.azimuth]).toEqual([true, expect.closeTo(Math.PI / 2)]);
    });

    it("is none that a pose, a clip or a window left, nor one from before the other side or a state", () => {
      const { v, view, canvas, rest } = live();
      const window = () => (Object.assign(canvas, { clientWidth: 500 }), view.resize());
      const same = () => v.navigate({ kind: "reset" }); // it is reset already
      for (const change of [same, () => v.selectPose("plank"), () => void v.selectClip("turn"), window]) {
        change();
        rest();
        expect(v.goesBack, `${change}`).toBe(false);
      }
      for (const change of [() => v.setOtherSide(true), () => void v.setState({ pose: "stand" })]) {
        v.navigate({ kind: "orbit", left: 1, up: 0 });
        rest();
        expect(v.goesBack).toBe(true);
        change();
        rest();
        expect(v.goesBack, `${change}`).toBe(false);
      }
    });
  });

  it("leaves a camera set by a state as it is, until it is moved by hand", () => {
    const { v, view } = framed();
    void v.setState({ camera: { type: "perspective", position: [0.3, 0.4, 0.9], target: [0, 0.3, 0], fov: 35 } });
    const { sight } = view;
    void v.setPose({ pose: "handstand" });
    v.render();
    expect(view.sight).toBe(sight);
  });
});
