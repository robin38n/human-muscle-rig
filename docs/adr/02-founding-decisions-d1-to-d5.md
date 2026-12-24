# 2. Founding decisions D1 to D5

**D1, the six muscles of the trunk that release 4.0 lacks:** rectus abdominis, latissimus dorsi, internal oblique, transversus abdominis, quadratus lumborum and multifidus.

- **Chosen: they come from release 3.0**, which is under CC BY 4.0 as 4.0 is ([sources.md](../sources.md)). It shows the same man in another posture: laid onto its namesake a bone of the trunk is 0.1 to 1.5 mm off on average, but it lies 1 to 2 cm elsewhere, turned by up to 9°. One smooth map, fitted on the bones and muscles both releases have, carries 3.0 onto 4.0 (`pipeline/older.py`); parts left out of its fit land 1.3 mm off on average for bones and 2.0 mm for muscles. How each of the six is taken: [ADR 8](08-geometry-weights-shading-and-x-ray.md).
- **Rejected: building them by script** from what lies around them. Measured against the source's, the latissimus ended 2.5 cm above the iliac crest and hardly touched the humerus, the rectus had nearly twice the volume, the quadratus lumborum lay a centimetre too far out, and the multifidus was a filling between its neighbours.
- **Rejected: sources under ShareAlike** (Z-Anatomy), which would put the release under their terms.

| Decision | Outcome |
|---|---|
| D2 name | `human-muscle-rig` |
| D3 copyright line | Robin Neubauer |
| D4 minimum iOS | iOS 18 for the integration notes; the assets need nothing newer than iOS 15 APIs |
| D5 lighter model | One simplified model for recent phones (A15-class GPUs and newer), no further variant: at most 45k triangles, one mesh, material and draw call, opaque, no x-ray, the same palette; GLB ≤ 2.6 MB, meshopt GLB ≤ 0.65 MB, USDZ ≤ 3.0 MB, the USDZ without the timeline ([ADR 24](24-files-for-an-app-bundle.md)) within the same 3.0 MB. The owner raised the first budget for [ADR 23](23-app-views-closeups-and-outline-cuts.md)'s cut and for the pike push-up clip with room for one more of its size ([ADR 32](32-compact-animations.md)). The main training groups stay separate structures; deep muscles show as patches; the fingers stay, simplified. Built beside the full model ([ADR 13](13.1-recipe-one-closed-surface.md)). It is no longer developed and releases from 2.0.0 on leave it out: the full model is not that large, and developing both is redundant work, as a second surface doubles what every change has to be checked on. Until then it is built as it is. |
