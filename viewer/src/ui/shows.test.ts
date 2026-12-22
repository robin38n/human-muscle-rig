import { render } from "svelte/server";
import { describe, expect, it } from "vitest";
import type { Viewer } from "../state.svelte";
import { meta, stubBrowser, viewer } from "../state/harness";
import Toolbar from "./Toolbar.svelte";
import ViewTab from "./ViewTab.svelte";

// The other side has its switch in both layouts: on the rail over the figure, and in a phone's View tab.
stubBrowser();

describe.skipIf(!meta)("the switch of the other side", () => {
  // the button on the rail and the label beside it, and the row in the View tab
  const rail = (viewer: Viewer) =>
    /class="rail-item other-side">(.*?)<\/div>/s.exec(
      render(Toolbar, { props: { viewer, open: true, onfold() {} } }).body,
    )![1];
  const row = (viewer: Viewer) =>
    /<label[^>]*><span>Other side(.*?)<\/label>/s.exec(render(ViewTab, { props: { viewer } }).body)![1];

  it("shows in both whether it is on", () => {
    const { v } = viewer(meta!);
    expect(rail(v)).toMatch(/aria-label="Other side \(S\)".*aria-pressed="false"/);
    expect(row(v)).not.toContain("checked");
    v.setOtherSide(true);
    expect(rail(v)).toContain('aria-pressed="true"');
    expect(row(v)).toContain("checked");
  });

  it("is off on the rail while Joints is open, and says why", () => {
    const { v } = viewer(meta!);
    expect(rail(v)).not.toContain("aria-disabled");
    v.setTab("joints");
    expect(rail(v)).toMatch(/aria-pressed="false" aria-disabled="true"/);
    expect(rail(v)).toContain("Not while Joints is open");
  });
});
