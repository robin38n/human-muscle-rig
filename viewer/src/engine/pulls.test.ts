import { describe, expect, it } from "vitest";
import { built, meta } from "./built";
import type { Meta } from "./meta";
import { Pulls } from "./pulls";
import { Rig, fromRotations } from "./rig";

/** The lever arms that the pipeline works out in the poses of a body: by turn, those of the lines that have one. */
interface Reference {
  turns: string[];
  lines: string[];
  poses: Record<string, Record<number, number>[]>;
}

// The built models and their lever arms (run the pipeline first); the tests skip without them.
const bodies: [string, Meta | null, Reference | null][] = [
  ["male", meta, built("build/verify/pulls.json")],
  ["female", built("unreleased/dist-female/human-muscle-rig.female.json"), built("build/female/verify/pulls.json")],
];

for (const [body, meta, reference] of bodies) {
  describe.skipIf(!meta?.muscles || !reference)(`the lever arms of the muscles of the ${body} body`, () => {
    if (!meta?.muscles || !reference) return;
    const rig = new Rig(meta);
    const pulls = new Pulls(meta, rig);
    const count = pulls.lines.length;
    const armsIn = (pose: string) => {
      const world = rig.world(fromRotations(rig, meta.poses[pose].rotations), meta.poses[pose].rootTranslation);
      return pulls.arms(world, pulls.axes(world));
    };

    it("have the turns and the lines of the pipeline in their order", () => {
      expect(pulls.turns.map((t) => `${t.part} ${t.side} ${t.what}`)).toEqual(reference.turns);
      expect(pulls.lines.map((l) => `${l.muscle}_${l.side}`)).toEqual(reference.lines);
    });

    // the poses of the metadata carry their rotations to 6 digits, the pipeline measured them unrounded
    it("are those of the pipeline in every pose", () => {
      for (const [pose, turns] of Object.entries(reference.poses)) {
        const arms = armsIn(pose);
        const apart = turns.flatMap((expected, i) => {
          const near = pulls.turns[i].kind === "slide" ? 1e-4 : 1e-5; // a share of the pull; metres
          return reference.lines.flatMap((line, k) => {
            const [got, arm] = [arms[i * count + k], expected[k] ?? 0];
            return Math.abs(got - arm) < near ? [] : [`${line} at ${reference.turns[i]}: ${got} not ${arm}`];
          });
        });
        expect(apart, pose).toEqual([]);
      }
    });

    it("are none about a turn of a joint that the line does not pass", () => {
      const arms = armsIn("squat_bottom");
      const soleus = pulls.lines.findIndex((l) => l.muscle === "soleus" && l.side === "r");
      const turned = pulls.turns.filter((_, i) => arms[i * count + soleus]).map((t) => `${t.part}_${t.side}`);
      expect(new Set(turned)).toEqual(new Set(["ankle_r"]));
    });
  });
}
