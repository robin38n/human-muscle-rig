# How a prop looks

For an app that draws equipment itself, because its setup comes without files (as those of a motion file do) or its scene is dark: what `finish`, `edge` and `bend` of a prop mean. An app that loads the [setup files](equipment.md#setups) has them drawn already, but for a dark scene's colours and the grain of foam.

Its shape is what holds and checks know of a prop. Three more words say how it looks, `finish`, `edge` and `bend`, all of them optional. An app that knows none of them draws the plain shapes in one colour and shows the same exercise.

## Finish: what it is made of

`finish` is a key of the metadata's `finishes` (since 1.1.0). Take `color` (sRGB, 0 to 255), `metalness` and `roughness` into a physically based material; in a dark scene take the colours of `dark` where it has them, so that the figure stays the brightest thing there. `deep` is the colour of what lies back in it. `none` is not drawn: it only marks where a hand or a foot is held (a thin line, or a small box inside a round post, whose upright face holds a palm). Without `finish`, or with a word you do not know, a prop is `plain`.

| Finish | `color` | `deep` | `dark.color` | `dark.deep` | Metalness | Roughness |
|---|---|---|---|---|---|---|
| `plain` | 72, 76, 84 | – | – | – | 0 | 0.8 |
| `steel` | 172, 175, 180 | – | 140, 143, 148 | – | 1 | 0.4 |
| `wood` | 220, 206, 182 | 60, 52, 42 | 126, 111, 90 | 30, 26, 21 | 0 | 0.7 |
| `concrete` | 244, 244, 241 | 150, 151, 151 | 80, 83, 88 | 34, 36, 39 | 0 | 0.95 |
| `padding` | 66, 69, 75 | – | – | – | 0 | 0.6 |
| `foam` | 88, 232, 152 | – | – | – | 0 | 0.85 |
| `rubber` | 72, 76, 84 | – | 118, 122, 130 | – | 0 | 0.9 |
| `textile` | 128, 131, 137 | – | – | – | 0 | 1 |
| `tape` | 128, 131, 137 | – | – | – | 0 | 0.9 |

In Swift, an entry of `finishes` and its material:

```swift
struct Finish: Decodable {
    struct Tones: Decodable { let color: [CGFloat]; let deep: [CGFloat]? }
    let color: [CGFloat]
    let deep: [CGFloat]?
    let dark: Tones?
    let metalness, roughness: Float

    @MainActor func material(deep back: Bool = false, darkScene: Bool = false) -> PhysicallyBasedMaterial {
        let tones = (darkScene ? dark : nil) ?? Tones(color: color, deep: deep)
        let c = ((back ? tones.deep : nil) ?? tones.color).map { $0 / 255 }
        var material = PhysicallyBasedMaterial()
        material.baseColor = .init(tint: .init(red: c[0], green: c[1], blue: c[2], alpha: 1))
        material.metallic = .init(floatLiteral: metalness)
        material.roughness = .init(floatLiteral: roughness)
        return material
    }
}
```

Some finishes add to the shape:

- `concrete`, a box, is cast in panels: `ceil(width / 0.9 m)` of them across its wider level side and `ceil(height / 1.3 m)` up, all alike, as thick as the box and 6 mm apart, each a box with its own edges rounded by `edge`. Behind the joints lies a core in `deep`, a box 6 mm smaller than the prop on every side; a single panel has none.
- `wood`, a box whose left and right sides (those square to x) are at least 0.2 m wide and 0.3 to 1.0 m high, has a hand slot in each: a level oblong with round ends, 120 mm long and 34 mm high, its middle 100 mm under the top, flat, in `deep`, 0.4 mm before the side.
- `tape`, a level cylinder, is a flat strip as long as the cylinder, 30 mm wide and as thick as its `radius`, its top along the cylinder's axis.
- `foam` has a grain of beads (below).
- The strap of a ring that has a finish is `textile`.

## Edge: how round its edges are

`edge` is in metres. On a box it is the radius of all twelve edges (in RealityKit the `cornerRadius` of `generateBox`). On a cylinder it rounds the rims of both ends; as much as the cylinder's `radius`, the ends are domes: a cylinder shorter by the radius and a sphere on its end. The lower end of an upright cylinder that stands on the floor (`at` y − `length` / 2 = 0) stays flat. An `edge` of a few millimetres may be left out. Holds, contacts and checks take the prop with its sharp edges, so skin at the very edge of a rounded box may lie over it by up to `edge`.

## Bend: a bar and its legs of one tube

A cylinder along x or z with `bend` is a bar whose two ends turn down: its axis runs straight to `bend` before `length` / 2 on either side, then in a quarter circle of the radius `bend` outward and down, and ends upright at ± `length` / 2, `bend` below the bar's height. The tube keeps its `radius` throughout. The legs are upright cylinders with the same `bend`: they stand where the curves come down and are listed up to the bar's height, and with `bend` known they are drawn that much lower (from the floor to `length` − `bend`). A hand holds such a bar on its straight part.

## Metal

It needs something to reflect. In RealityKit the scene's image-based light does. In three.js, whose directional lights alone leave metal black, give the metal's material an environment of its own, so that nothing else changes its light: `envMap` from a `PMREMGenerator` over a `RoomEnvironment`, `envMapIntensity` 0.7 (`viewer/src/engine/props.ts`).

## The grain of foam

It is that of hard foam: beads pressed together until they fill the space between them, without holes. Two maps show it, one of colours and one of normals, both of a tile of 128 mm with 256 pixels a side, repeated; `viewer/src/engine/foam.ts` makes them, the same every time:

1. Random numbers: from `x = 7`, each `x ← (1103515245 · x + 12345) mod 2³¹` gives one, `r = x / 2³¹`.
2. Beads: 24 rows of 24, a little over 5 mm each. Bead `i` of row `j`, row after row, takes four numbers `r₁` to `r₄`. Its middle, counted in beads from the tile's corner, is `(i + 0.5 + (j mod 2) / 2 + 0.35 (2 r₁ − 1), j + 0.5 + 0.35 (2 r₂ − 1))`; its tone is `1 + 0.16 (2 r₃ − 1)`, times 0.12 where `r₄ < 0.15`: a dark bead among the others.
3. Height: at the middle of each pixel, with the tile wrapped round, `d₁ ≤ d₂` are the distances to the two nearest beads' middles in metres, `u = min(1, (d₂ − d₁) / 0.0013)` and `h = u² (3 − 2u)`: 0 at the ground of the groove between two beads, 1 on a bead.
4. Colour: the finish's `color` in linear light, times the nearest bead's tone, times `0.55 + 0.45 h`, back to sRGB. The material's own colour is white.
5. Relief: `0.0006 m · h`, its normal `(−∂x, −∂y, 1)` normalised, from half the difference of the two neighbouring pixels.

Round a cylinder the tile repeats `round(2π · radius / 0.128)` times, along it every 128 mm, and on its ends it lies flat. To check a port, the colour and, as `127.5 + 127.5 n`, the normal at a few pixels (column, row): (0, 0) 88, 231, 151 and 157, 154, 249; (160, 0) 75, 202, 131 and 70, 185, 226; (120, 100) 84, 222, 145 and 165, 128, 249; (40, 0), on a dark bead, 26, 83, 51 and 88, 189, 232.
