# Progress in pictures

What one can see change on the model, before and after: the same pose and the same camera in every row. All of it is rendered from the model itself. How a thing works today, and why, is in the [design decisions](../adr/README.md); a picture here stays as it was taken.

A new entry comes with the change it shows, at the top: what changed in a sentence or two, what was measured in a small table, and one picture named `YYYY-MM-topic.jpg`. `tools/progress-pictures.mjs` makes it: `YYYY-MM-topic.json` says which poses, layers and cameras its rows show, and the tool is run once on the model before the change and once after it.

## The bent hip, in release 1.1.1

A muscle at the side of the hip, the tensor fasciae latae, came out through the band beside it as soon as the hip was bent, and next to it a gap showed the bone. Its end followed the thigh only part of the way. Now it stays beneath the band and fills the gap.

| Hip bent by 115 degrees, him / her | 1.1.0 | 1.1.1 |
|---|---|---|
| Of the muscle's points that lie beneath the band at rest, outside it | 43 / 31 % | 5 / 2 % |
| How far at most | 10.5 / 6.7 mm | 2.5 / 2.0 mm |

![The bent hip of both bodies from the side, in 1.1.0 with a tip of the muscle over the thigh, in 1.1.1 without](2026-12-bent-hip.jpg)

## Shoulders, back and armpits with the arms raised

Hanging, the figure kept its shoulders low, latissimus stood off the back like a wing and the skin tore into jags at the armpit. Now the weight draws the shoulders up beside the head, the broad muscles lie on the body and bulge where they are drawn together, and the armpit opens evenly ([ADR 9](../adr/09-shoulder-weights-and-body.md), [ADR 44](../adr/44-skin-and-fat.md)).

| In a hang from rings, him / her | before | after |
|---|---|---|
| The shoulder joint higher than with the arms down | 50 / 44 mm | 87 / 77 mm |
| Latissimus' inner side more than 18 mm further off the body than at rest | 4.3 / 4.1 % | 0.5 / 0 % |
| Volume the middle of the deltoid keeps | 0.52 / 0.53 | 0.82 / 0.85 |
| Skin round the shoulder drawn to more than twice its length | 4.0 / 2.0 % | 1.1 / 1.0 % |

How far a relaxed hang draws the shoulders up is derived, not measured.

![A woman hanging from rings, from the front, from the side and her muscles from behind, before and after: the shoulders beside the chin instead of below it, the armpits smooth instead of jagged, latissimus on the ribs instead of standing off like a wing](2026-12-raised-arms.jpg)

## The releases

The viewer as it was at [1.0.0](https://github.com/robin38n/human-muscle-rig/blob/v1.0.0/docs/img/viewer.jpg) and at [1.1.0](https://github.com/robin38n/human-muscle-rig/blob/v1.1.0/docs/img/viewer.jpg).
