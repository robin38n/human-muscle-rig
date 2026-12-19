# 2. Founding decisions D1 to D5

**D1, the six missing muscles.** Release 4.0 lacks rectus abdominis, latissimus dorsi, internal oblique, transversus abdominis, quadratus lumborum and multifidus. Release 3.0 has them, but its README and file headers still say CC BY-SA 2.1 JP (sources.md).

- **Chosen, A:** build on 4.0 and fill the gaps by script. The abs are carved from the external-oblique sheet, which carries the six-pack relief; the lats and the four deep muscles are generated over what lies beneath them. The assets stay unambiguously CC BY 4.0, at the cost of plainer generated lats.
- **Rejected, B:** use 3.0 and rely on the licence page. A licensor who disagrees forces a relicence or a rebase, and 3.0 and 4.0 differ everywhere, so they do not mix.
- **Rejected, C:** accept ShareAlike (3.0 or Z-Anatomy), which buys nothing A cannot reach.
- 3.0 stays out for good (owner).

| Decision | Outcome |
|---|---|
| D2 name | `human-muscle-rig` |
| D3 copyright line | Robin Neubauer |
| D4 minimum iOS | iOS 18 for the integration notes; the assets need nothing newer than iOS 15 APIs |
| D5 lighter model | One simplified model for recent phones (A15-class GPUs and newer), no further variant: at most 45k triangles, one mesh, material and draw call, opaque, no x-ray, the same palette; GLB ≤ 2.6 MB, meshopt GLB ≤ 0.65 MB, USDZ ≤ 3.0 MB, the USDZ without the timeline ([ADR 24](24-files-for-an-app-bundle.md)) within the same 3.0 MB. The owner raised the first budget for [ADR 23](23-app-views-closeups-and-outline-cuts.md)'s cut and for the pike push-up clip with room for one more of its size ([ADR 32](32-compact-animations.md)). The main training groups stay separate structures; deep muscles show as patches; the fingers stay, simplified. Built beside the full model ([ADR 13](13.1-recipe-one-closed-surface.md)). |
