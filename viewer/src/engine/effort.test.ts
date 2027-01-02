import { describe, expect, it } from "vitest";
import { checkUse, differ, sided, useAt } from "./effort";
import type { Use } from "./meta";

const IDS = new Set(["soleus_r", "soleus_l", "tibialis_r", "tibialis_l", "diaphragm"]);

describe("the muscles in use over a clip", () => {
  it("take an id without its side for both, and leave one the model does not know as it is", () => {
    expect(sided({ soleus: 1, tibialis_l: 2, diaphragm: 3, gone: 4 }, IDS)).toEqual({
      soleus_r: 1,
      soleus_l: 1,
      tibialis_l: 2,
      diaphragm: 3,
      gone: 4,
    });
  });

  it("are muscles of the model, each in one role, and only one in use has an effort, as the pipeline has it", () => {
    const check =
      (use: Use, effort = {}) =>
      () =>
        checkUse({ use, effort }, IDS, "pose a");
    const both = { drives: { soleus: 1 }, holds: { tibialis_r: 0.5 } };
    expect(check(both, { soleus_r: [1, 2], tibialis: [1, 2] })).not.toThrow();
    expect(check({ drives: { gone: 1 } })).toThrow("pose a: use: 'gone' is no muscle");
    for (const twice of ["soleus", "soleus_r"])
      expect(check({ drives: { soleus: 1 }, holds: { [twice]: 0.5 } }), twice).toThrow(`'${twice}' is there twice`);
    expect(check({ drives: { soleus_r: 1 } }, { soleus_l: [1, 2] })).toThrow("effort: 'soleus_l' is not in `use`");
  });

  const use: Use = { drives: { soleus_r: 0.8 }, holds: { tibialis_r: 0.3 } };
  const effort = { soleus_r: [10, 80, 40] };

  it("work as hard as the steps on both sides of the time say, one without any as at its hardest", () => {
    const at = (share: number) => useAt(use, effort, share);
    expect(at(0)).toEqual({ drives: { soleus_r: 0.1 }, holds: { tibialis_r: 0.3 } });
    expect(at(0.25).drives!.soleus_r).toBeCloseTo(0.45);
    expect(at(0.5).drives!.soleus_r).toBeCloseTo(0.8);
    expect(at(0.75).drives!.soleus_r).toBeCloseTo(0.6);
    expect([at(1), at(1.2)].map((u) => u.drives!.soleus_r)).toEqual([0.4, 0.4]);
    expect(at(-1).drives!.soleus_r).toBe(0.1);
  });

  it("differ where it shows: another muscle, another role, or one that works harder by a colour step", () => {
    expect(differ(use, { ...use })).toBe(false);
    expect(differ(use, { ...use, drives: { soleus_r: 0.802 } })).toBe(false);
    expect(differ(use, { ...use, drives: { soleus_r: 0.81 } })).toBe(true);
    expect(differ(use, { ...use, drives: { soleus_l: 0.8 } })).toBe(true);
    expect(differ(use, { drives: use.holds, holds: use.drives })).toBe(true);
    expect(differ(use, { drives: use.drives })).toBe(true);
    expect([differ(null, null), differ(null, {}), differ({}, null)]).toEqual([false, true, true]);
  });
});
