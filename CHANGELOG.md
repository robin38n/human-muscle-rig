# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Releases follow SemVer on the asset contract described in `docs/INTEGRATION.md`.

## Unreleased

### Added
- Vertical slice of the trunk: 58 highlightable structures in three layers (muscles, bones, connective), 7 joints, clips `crunch` and `side_bend`.
- Pipeline from checksummed BodyParts3D 4.0 source data to `dist/`: voxel-lattice geometry stage, generators for the six muscles the source lacks, spine rig, harmonic skin weights with per-structure joint whitelists, baked occlusion and muscle border lines in the palette.
- Exports written by the pipeline itself: GLB, meshopt GLB, USDZ with all clips on one timeline, one USDZ per clip, metadata JSON with schema, default palette. Rebuilds are byte-identical.
- Verification: glTF validator, `usdchecker --arkit`, structure, budget, symmetry and deformation checks, and one skinning reference that OpenUSD, Blender's importer, three.js and RealityKit all have to reproduce. Contact sheets compare three renderers.
- Web viewer with highlight, x-ray and isolate modes and clip playback.
- RealityKit checker (`tools/rkcheck`) with offscreen renders.
- Design proposal, licence verification record and integration notes.
