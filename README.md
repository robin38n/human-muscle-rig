# myofigure (working title)

An open, stylised, rigged 3D muscle figure for exercise visualization, built by a reproducible script pipeline. Any muscle can be highlighted at runtime; bones and tendons show through an x-ray mode. Targets RealityKit (USDZ) and glTF runtimes.

**Status: design review.** There is no model yet. Read [docs/DESIGN.md](docs/DESIGN.md) for the proposal and [docs/sources.md](docs/sources.md) for the licence record.

## Try the spike

Proves the export route: a skinned, animated, palette-textured USDZ authored with `usd-core`, checked and rendered by RealityKit. Needs macOS with Xcode and `uv`.

```sh
cd spikes/usd-realitykit
uv run --python 3.13 --with usd-core==26.11 --with numpy python make_test_usdz.py out
usdchecker --arkit out/test.usdz
xcrun swiftc -swift-version 5 -parse-as-library -O rkcheck.swift -o rkcheck
./rkcheck out/test.usdz out      # prints the entity structure, writes out/rk_*.png
```

## Licence

Planned: code MIT, model assets CC BY 4.0. The model will be derived from BodyParts3D, © The Database Center for Life Science, licensed under CC Attribution 4.0 International. Licence files are added once the design is approved.
