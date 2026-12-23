import { describe, expect, it } from "vitest";
import type { DebugState } from "../debug";
import { type Other, OtherBody, shownBy, viewBeside, viewInstead } from "./other.svelte";

// What the other body is handed of this one's view, beside it and in its place, and how it follows it.

// The other body's data: the poses, clips and setups it has, by key.
const has = (keys: string[]) => (view: Partial<DebugState>) =>
  [view.pose, view.clip?.name, !view.pose && !view.clip ? view.setup : null].every((k) => !k || keys.includes(k));
const HERS = {
  has: has(["examples/plank", "examples/turn", "library/hers.json/arch", "file/plank", "rings"]),
  startPose: "examples/stand",
};

const STATE = {
  about: "a state",
  theme: "dark",
  scene: { floor: "off" },
  marks: [{}],
  file: { name: "mine.json", motion: {} },
  making: null,
  compareBodies: true,
  mode: "xray",
  angles: { neck: { flexion: 3 } },
  rootTranslation: [0, 0.1, 0],
  setup: null,
  pose: null,
  clip: null,
} as unknown as DebugState;
const of = (more: object) => shownBy(viewBeside({ ...STATE, ...more }), HERS);
const STANDS = { pose: "examples/stand", clip: null, useFrom: null, hold: undefined, reach: undefined };

describe("the other body's view", () => {
  const kept = { theme: "dark", scene: { floor: "off" }, mode: "xray", angles: STATE.angles, rootTranslation: [0, 0.1, 0], setup: null }; // prettier-ignore

  it("is this one's, without what is this body's own: marks, the file, the clip being made, the comparison", () => {
    expect(of({ pose: "plank" })).toEqual({ view: { ...kept, pose: "examples/plank", clip: null }, lacks: false }); // by its full key
    const clip = { name: "examples/turn", time: 0.5 };
    expect(of({ clip: { ...clip, name: "turn" } })).toEqual({ view: { ...kept, pose: null, clip }, lacks: false });
    expect(of({ clip }).view.clip).toEqual(clip);
    const shelved = { pose: "library/hers.json/arch" }; // a library file of the same name on her body is hers
    expect(of(shelved)).toEqual({ view: { ...kept, ...shelved, clip: null }, lacks: false });
    expect(of({ setup: "rings" }).lacks).toBe(false); // an own pose goes along, on equipment she has
  });

  it("stands as it starts where it has none of the pose, the clip or the equipment named, and lacks it", () => {
    for (const more of [
      { pose: "file/lean" }, // the open file's
      { pose: "file/plank" }, // also where the file open on her has one of its name
      { clip: { name: "file/sway", time: 0.6 } }, // a clip of the open file at its time
      { clip: { name: "making/my_clip", time: 1 } }, // the clip being made
      { pose: "library/his.json/arch" }, // a library file she has none of
      { setup: "crate", hold: { heel_r: { prop: "top" } }, reach: ["thigh_r"] }, // an own pose on the file's equipment
    ]) {
      expect(of(more), JSON.stringify(more)).toEqual({ view: { ...kept, ...more, ...STANDS }, lacks: true });
    }
    // what it was taken over from is left out where it is this body's file
    expect(of({ useFrom: { kind: "pose", name: "file/lean" } }).view.useFrom).toBeNull();
    const useFrom = { kind: "pose", name: "examples/plank" };
    expect(of({ useFrom: { ...useFrom, name: "plank" } }).view.useFrom).toEqual(useFrom);
  });

  it("in this one's place has what is written on this one by its angles, without the equipment it was written for", () => {
    const instead = (more: object) => viewInstead({ ...STATE, setup: "gym", ...more });
    expect(instead({ pose: "plank" })).toEqual({ ...kept, setup: "gym", pose: "examples/plank", clip: null });
    const byAngles = { ...kept, setup: null, pose: null, clip: null };
    expect(instead({ pose: "file/lean", hold: { heel_r: { prop: "top" } } })).toEqual(byAngles);
    expect(instead({ clip: { name: "making/my_clip", time: 1 } })).toEqual(byAngles);
  });
});

describe("the other body following", () => {
  // this body's view, and the other body as a record of what it was asked
  function pair(shows = true) {
    const own = { angles: STATE.angles, rootTranslation: STATE.rootTranslation, holds: null, reach: [] };
    const figure = {
      pose: null as string | null,
      clip: null as string | null,
      time: 0,
      setup: null,
      useFrom: null,
      own,
    };
    const source = { figure, state: () => ({ ...STATE, pose: figure.pose, clip: figure.clip && { name: figure.clip, time: figure.time } }) as DebugState }; // prettier-ignore
    const asked = { shown: [] as Partial<DebugState>[], followed: [] as [string | null, number][] };
    let done = () => {};
    const other: Other = {
      ...HERS,
      take: (view) => {
        asked.shown.push(view);
        return new Promise((resolve) => (done = () => resolve(shows)));
      },
      follow: (clip, time) => asked.followed.push([clip, time]),
    };
    const body = new OtherBody(source as never, other);
    return { figure, asked, body, done: () => done() };
  }

  it("takes the camera and the time each frame, and the view where it changed, one handing at a time", async () => {
    const { figure, asked, body, done } = pair();
    figure.pose = "plank";
    body.follow();
    body.follow(); // unchanged
    expect([asked.shown.map((v) => v.pose), asked.followed]).toEqual([
      ["examples/plank"],
      [
        [null, 0],
        [null, 0],
      ],
    ]);
    figure.pose = "file/lean";
    body.follow(); // changed while the first is handed: handed after it, once
    figure.pose = "plank";
    body.follow();
    done();
    await Promise.resolve();
    done();
    await body.shown;
    expect([asked.shown.map((v) => v.pose), body.lacks]).toEqual([["examples/plank", "examples/plank"], false]);
    Object.assign(figure, { pose: null, clip: "file/sway", time: 0.25 });
    body.follow();
    done();
    await body.shown;
    expect([asked.shown.at(-1)!.pose, asked.followed.at(-1), body.lacks]).toEqual(["examples/stand", ["file/sway", 0.25], true]); // prettier-ignore
  });

  it("stands as it starts where it cannot show a view, and takes nothing more once it is to follow no more", async () => {
    const { figure, asked, body, done } = pair(false);
    figure.pose = "plank";
    body.follow();
    done(); // refused
    await Promise.resolve();
    await Promise.resolve();
    done();
    await body.shown;
    expect([asked.shown.map((v) => v.pose), body.lacks]).toEqual([["examples/plank", "examples/stand"], true]);
    figure.pose = "turn";
    body.follow();
    figure.pose = "plank";
    body.follow();
    body.stop();
    done();
    await body.shown;
    expect(asked.shown).toHaveLength(3);
  });

  it("catches up with what changed while it was handed a view", async () => {
    const { figure, asked, body, done } = pair();
    figure.pose = "plank";
    let there = false;
    const caught = body.caughtUp().then(() => (there = true));
    const turn = async () => {
      done();
      for (let i = 0; i < 6; i++) await Promise.resolve();
    };
    figure.pose = "turn"; // no frame drawn since: it is seen once the first is shown
    await turn();
    expect([there, asked.shown.map((v) => v.pose)]).toEqual([false, ["examples/plank", "examples/turn"]]);
    await turn();
    await caught;
    expect(asked.shown).toHaveLength(2);
  });
});
