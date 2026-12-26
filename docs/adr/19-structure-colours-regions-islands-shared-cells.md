# 19. Structure colours: regions, islands, shared cells

A patch shows the working muscle that lies under one that does not: painting the covering would claim it works, painting only the deep one shows nothing. A patch is a whole region with a smooth outline, as regions classified face by face came in pieces and, where two entries met, the first took the face (the patchiness the owner saw).

- **"Colours read clean"** (`verify.check_clean`, `regions.Regions`). Limits: no island, at most 1 cm² sticking out; 4 cm² lies above every island measured, 1 cm² between clean (0.5) and jagged (1.6–2.4) regions.
- **Shared cells:** 378 (external oblique: iliopsoas with internal oblique and transversus), 380 (trapezius lower: rhomboids with erector spinae), 382 (trapezius upper: splenius with erector spinae). Retired 334, 338 and 358; lighter-only 348 and 354.
- **Small regions** join their neighbour (`patches.MIN_AREA`): under 4 cm² on the lighter models, under 6 cm² on the full one, whose cut the female body takes over ([ADR 43](43-female-body-derived-from-the-male.md)) with 0.77 of the area in places. A region that was large enough stays (`patches._whole`): the cut averages it once more, which took a small one below the limit on some meshes, and with it the patch.
- A structure's own outline against its neighbours is anatomy and is not judged. The colour rule is the owner's ([ADR 14](14-goal-and-known-gaps.md) "Decided").
