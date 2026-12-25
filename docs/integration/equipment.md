# Equipment and holds

For an app that shows a pose or clip on a bar, a wall, a box or rings, or needs to know where hands and feet are held: the files of a setup, the shapes, the places on the body, and what to draw each frame for rings and bands.

## Setups

A clip or a pose can be performed on equipment, or held on the floor by more than its lowest point. It then names a `setup`, and `setups` lists its props and the files that hold them:

```json
"setups": {"pullup_bar": {
  "files": {"glb": "human-muscle-rig.setup.pullup_bar.glb", "usdz": "human-muscle-rig.setup.pullup_bar.usdz"},
  "props": [
    {"id": "bar", "kind": "cylinder", "at": [0.0, 2.3, 0.0], "axis": "x", "radius": 0.014, "length": 1.2, "finish": "steel"},
    {"id": "post_r", "kind": "cylinder", "at": [-0.64, 1.195, 0.0], "axis": "y", "radius": 0.0375, "length": 2.39, "finish": "steel", "edge": 0.0375},
    {"id": "collar_r", "kind": "cylinder", "at": [-0.64, 2.3, 0.0], "axis": "y", "radius": 0.044, "length": 0.06, "finish": "steel", "edge": 0.004}
  ]}}
```

(and the same post and collar on the left).

A GLB holds a node named after the setup with one child per prop, named by its `id`; a USDZ holds `/Setup` with one mesh per prop, also named by `id`. Both are in the figure's world (metres, +Y up, +Z front, the floor at y = 0), in the materials of what each prop is made of, named by it (`steel`, `wood_deep`; [How a prop looks](prop-looks.md)), with normals, no texture and no animation. Each prop's mesh is centred on its own origin and placed by a translation (`at`), so you can also pick a prop by its id and move it alone; one that is not drawn has an empty node there. A ring's node stands at its `at` and holds two meshes, `ring` and `strap`, as the ring hangs when nothing holds it; where a hand holds it, set their transforms each frame ([Rings](#rings)). A band's node stands at its `at` and is empty: draw the strand each frame ([A band](#a-band)), or nothing shows.

To place a setup, add it as a sibling of the figure (a GLB scene, a USDZ entity) under the node that carries the figure, with no transform: the root translation of a clip or pose already puts the figure where the props are. When you move the figure as a whole, move the setup with it. Show the setup that the playing clip or shown pose names and hide the others; a clip or pose without `setup` needs only the floor.

A prop is a `box` (`size` along x, y and z) or a `cylinder` (`radius`, `length`, lying along the model axis `axis`), centred at `at`, or a `ring` that hangs on a strap of `strap` metres from the point `at`, `radius` to the middle of its tube, whose own radius is `tube`, or a `band`, a round strand from the point `at` to the point of the anchor `anchor`, `length` long at rest, stretched at most to `longest`, `radius` thick at rest. A kind your app does not know can be left out: the figure is placed without it, as the root translation is baked. The metadata describes the same shapes as the files do, for apps that need the numbers: for collisions, or for anchors that sit on a prop (a hold names it by `id`).

## Anchors

The root translation of such a clip or pose, and the root's rotation where the holds turned the figure, already put it where it belongs, so playing it needs nothing new. Anchors and holds are for apps that pose by hand.

`anchors` names places on the body. With `joint` and `offset` an anchor is a point that moves with that joint: `offset` metres from it in the rest pose. `region` lists joints; the surface bound mostly to them is what lies against the prop. An anchor with a region and no point rests on a plane with whatever part of the region reaches furthest (`toes_r`, `upper_back`, `back`, `hips_front`). With `within` as well, it is the part of the region within that many metres of the point in the rest pose that rests on a plane, so that `heel_r` stands on the floor with its underside and leans on a wall with its back; on a point, a line or as a pin the point is held. A foot is flat on the floor when `heel` and `ball` both are.

| Anchor (`_r`, and `_l` alike) | Place |
|---|---|
| `palm_r` | the middle of a bar in the closed right hand |
| `palm_heel_r` | the middle of a bar under the heel of the palm, a hand on top of it |
| `false_grip_r` | the middle of a bar in the crease of the wrist flexed over it |
| `flat_palm_r` | the middle of the open hand on the floor |
| `hand_back_r`, `fist_r` | the back of the hand; the knuckles of a closed fist |
| `forearm_r` | the ulnar border of the forearm |
| `upper_arm_back_r` | the back of the upper arm 60 % of the way to the elbow, which a knee rests on in a tripod headstand |
| `ball_r`, `heel_r` | the ball of the foot; the underside of the heel |
| `foot_edge_r`, `instep_r`, `ankle_r` | the outer edge of the foot; the top of the foot; the outer ankle |
| `knee_r`, `shin_r` | the front of the knee; the front of the shin |
| `seat_r` | the sit bone (on `pelvis`) |
| `crown`, `forehead` | the top of the head on the midline; the forehead |
| `toes_r`, `upper_back`, `back`, `hips_front`, `body` | regions without a point |

`palm`, `palm_heel` and `false_grip` also have `along`, the line of the hand a bar or a ring's tube lies along, and `back`, the direction out of the back of the hand, unit vectors in the rest pose that turn with the joint. A place on the skin has a `facing`, the unit direction in the rest pose in which the skin there faces out of the body. Hold a seated figure by its seat and heels, a kneeling one by its knees, shins or insteps, one on its side by the edge of its foot and its forearm: the placement turns the figure until they all rest on the floor.

## Holds

`hold` on a pose, and `holds` on a clip (a list of `{time, hold}`, each applying from its time on), say by anchor where it is held: `{"kind": "line", "prop": "bar", "point": [...], "axis": [...]}` keeps it on the line through `point` along `axis`, free to slide along it; `point` at that point; `plane` on the plane through `point` with `normal` (a region rests on it with its furthest part); `pin` where it was when the hold began; `{"kind": "body", "anchor": "knee_l"}` on another place of the same body (a hand on a foot, an ankle on a knee). `prop` is the prop the target lies on, or `floor`. A hold on the body moves nothing: placement leaves it out, and the pose meets it by its angles (the build and `pipeline motion` report how far off it is: the held point at most 5 mm from the surface of the place it is held on, the held tissue at most 15 mm under that surface along the place's `facing`, and the two places facing each other). How the figure is put on its holds: [Keeping a figure on its holds](placing.md).

## Rings

A pair of rings is two props of kind `ring` (the example setup `rings`: 0.5 m apart, 180 mm across inside and 28 mm thick, on straps of 1.1 m from a bar at 3.6 m). A hold on a ring is a `point`: where the ring's tube lies in the hand when its strap is taut, straight below `at` or swung ([Motion files](motion-files.md#a-hold)), with `tilt`, the degrees the ring leans off its strap towards the back of the hand. The figure is placed on that point as on any; a strap cannot push, so a held ring is always at its strap's length. Held by `palm`, `false_grip` or `palm_heel`, one hand per ring; in a clip a ring is held from the first key to the last by one hand (letting it go would leave it to swing, which is not modelled).

**A ring that moves while it is held:** a key that holds a ring by the same hand at another `swing` or `tilt` than the key before moves it there between the two keys. The hold that the key begins has `from` on the ring's entry, the time of the key before. From then to the hold's own time, the ring's swing (the x and z of its point less those of `at`) and its tilt go from those of the hold before to its own by the keys' ease u = s² (3 − 2s), s the share of that time gone, and its point is where its taut strap holds a ring so swung and leaning (`grip` below): it moves on the sphere about its strap's top, and the hand is held there in every frame, the frame the hold begins included; an arm that reaches a ring keeps nothing of the hand's turn ([Limbs that reach](placing.md#limbs-that-reach), step 2). A passed key does not change that ease: the ring stops at every key. `ring_targets` in `pipeline/anchors.py` is the reference, `ringTargets` in `viewer/src/engine/rings.ts` does the same (`clipFrames` takes the setup's props for it).

Each frame, for each ring of the setup on show: take the entry of the hold in force that names it (`prop`, with `tilt`; where the ring moves, its tilt in that frame), its anchor's world point `g` (`offset` turned and moved by the anchor's joint) and the anchor's `along` and `back` turned by that joint (`t`, `b`). Let `s` be the unit direction from `g` to `at`; the ring's tube at `g` lies along `τ`, `t` made square to `s`; `k = s × τ`, negated where it points away from `b`; `u = cos(tilt) s + sin(tilt) k` runs from `g` to the ring's middle `g + radius · u`. The strap runs from `at` to `e = g + 2 · radius · u`, its width along `τ`. Set the node `ring` (under the ring's node at `at`) to the rotation whose columns are `u × τ`, `u`, `τ` and the translation `g + radius · u − at`, and `strap` to the rotation whose columns are `d × τ`, `d`, `τ` with `d` the unit direction from `e` to `at`, stretched along y by `|at − e| / strap` (1 within 1 % where the hand is on its target). A ring that nothing holds keeps the file's transforms. The reference is `viewer/src/engine/rings.ts`. In Swift:

```swift
enum Ring {
    static func grip(top: SIMD3<Float>, strap: Float, radius: Float, swing: SIMD2<Float> = .zero, tilt: Float = 0) -> SIMD3<Float> {
        let phi = tilt * .pi / 180
        let reach = 2 * radius * cos(phi) + (strap * strap - pow(2 * radius * sin(phi), 2)).squareRoot()
        let down = (reach * reach - swing.x * swing.x - swing.y * swing.y).squareRoot()
        return top + SIMD3<Float>(swing.x, -down, swing.y)
    }

    static func held(top: SIMD3<Float>, strap: Float, radius: Float, grip: SIMD3<Float>, along: SIMD3<Float>,
                     back: SIMD3<Float>, tilt: Float) -> (ring: Transform, strap: Transform) {
        let s = normalize(top - grip)
        let tangent = normalize(along - dot(along, s) * s)
        var k = cross(s, tangent)
        if dot(k, back) < 0 { k = -k }
        let phi = tilt * .pi / 180
        let up = cos(phi) * s + sin(phi) * k
        let end = grip + 2 * radius * up
        let alongStrap = normalize(top - end)
        let ringTurn = simd_quatf(simd_float3x3(cross(up, tangent), up, tangent))
        let strapTurn = simd_quatf(simd_float3x3(cross(alongStrap, tangent), alongStrap, tangent))
        return (Transform(scale: .one, rotation: ringTurn, translation: grip + radius * up - top),
                Transform(scale: [1, length(top - end) / strap, 1], rotation: strapTurn, translation: .zero))
    }
}
```

## A band

A band is one round strand, taut, from its `at` (on a box or a cylinder of its setup, or on the floor) to the point of a point anchor of the body, named with its side (`instep_r`), such as `{"id": "band", "kind": "band", "at": [-0.08, 2.29, 0.01], "anchor": "instep_r", "length": 1.0, "longest": 2.5, "radius": 0.006}` from the pull-up bar to the right instep, 1 m at rest and 12 mm thick, stretching to 2.5 m. It holds nothing: the figure is placed, held and judged as without it, so an app that does not know bands shows the same figure without the band. It belongs to the setup, the same in every frame of a clip.

Each frame, for each band of the setup on show: its free end `e` is the anchor's point (`offset` turned and moved by the anchor's joint); `d = e − at`, its length now `|d|`. Draw it only where `length ≤ |d| ≤ longest` (slack it would sag, beyond `longest` tear; a pose the checks pass is neither): a cylinder of height 1 along y and radius `radius`, centred on its origin, under the band's node, turned from y to `d`, moved by `d / 2` and scaled by `√(length / |d|)` across and `|d|` along (rubber keeps its volume, so it thins as it stretches). The reference is `viewer/src/engine/bands.ts`. In Swift:

```swift
enum Band {
    static func drawn(top: SIMD3<Float>, end: SIMD3<Float>, length: Float, longest: Float) -> Transform? {
        let d = end - top
        let now = simd_length(d)
        guard now >= length, now <= longest else { return nil }
        let thin = (length / now).squareRoot()
        return Transform(scale: [thin, now, thin], rotation: simd_quatf(from: [0, 1, 0], to: d / now), translation: d / 2)
    }
}
```

Refused when the file is read: `longest` not above `length`, `at` off a box, a cylinder and the floor (by more than 1 cm), an anchor that is not a point anchor with its side, a hold on a band. Not modelled: a slack band, loops, a band round something on its way, both ends on the body, an end that slides, the band's pull.
