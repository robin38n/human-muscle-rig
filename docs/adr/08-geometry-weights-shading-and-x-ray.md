# 8. Geometry, weights, shading and x-ray

![The trunk slice in the web viewer](../img/slice.jpg)

- **Geometry:** soft tissue is partitioned on one voxel lattice and re-meshed, not simplified mesh by mesh: neighbours tile without gaps, and generating a muscle is a voxel operation.
- **Weights:** structures are limited to the joints they attach to, and surplus influences fold into neighbouring joints of the skeleton instead of being renormalised: the shared field alone tore the belly (six joints, four influences).
- **Shading:** the palette bakes occlusion and a darker line where two muscles meet ([ADR 23](23-app-views-closeups-and-outline-cuts.md)).
- **X-ray** draws highlighted structures solid in the viewer, the reference renders and RealityKit (there by a second instance), and "highlights visible" requires every highlighted shot to show its highlight in every renderer. Isolate in RealityKit needs a separate opacity mask; clips play on the rig entity (INTEGRATION).
- **Generated muscles:** internal oblique and transversus are layers of constant thickness under the external oblique; the latissimus ends below teres major, with a band to the humerus as its tendon. A structure may name a `surface` that lights up with it in the normal view (the erector spinae names the thoracolumbar fascia over it).
- The owner accepted route A and the generated lats on the trunk slice that went through every export and check first; the 120k triangle target is not binding.
