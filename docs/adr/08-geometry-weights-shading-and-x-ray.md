# 8. Geometry, weights, shading and x-ray

![The trunk slice in the web viewer](../img/slice.jpg)

- **Geometry:** soft tissue is partitioned on one voxel lattice and re-meshed, not simplified mesh by mesh: neighbours tile without gaps, and generating a muscle is a voxel operation.
- **Weights:** structures are limited to the joints they attach to, and surplus influences fold into neighbouring joints of the skeleton instead of being renormalised: the shared field alone tore the belly (six joints, four influences).
- **Shading:** the palette bakes occlusion and a darker line where two muscles meet ([ADR 23](23-app-views-closeups-and-outline-cuts.md)).
- **X-ray** draws highlighted structures solid in the viewer, the reference renders and RealityKit (there by a second instance), and "highlights visible" requires every highlighted shot to show its highlight in every renderer. Isolate in RealityKit needs a separate opacity mask; clips play on the rig entity (INTEGRATION).
- **The trunk's muscles from release 3.0** ([D1](02-founding-decisions-d1-to-d5.md)) compete for their voxels like any part of 4.0. Internal oblique, transversus and latissimus have their aponeurosis in one mesh with the muscle, so each begins `beside` an edge: the two sheets of the belly wall beside the rectus, which they sheathe, the latissimus beside the thoracolumbar fascia. The source marks no border there, so that line is this model's (`generate.edges`); the fascia is the rest of the mesh and, over the sacrum, a sheet on the muscles. The rectus has the muscle's outline and thickness but lies forward, at the front of its sheath, where the external oblique's aponeurosis shows the tendinous intersections: left behind the two sheets the model does not show, 7 mm deeper, it would sink in beside the linea alba. The inguinal ligament, also from 3.0, is the lower edge of the external oblique.
- A structure may name a `surface` that lights up with it in the normal view (the erector spinae names the thoracolumbar fascia over it).
- The 120k triangle target is not binding.
