# Progress in pictures

What one can see change on the model, before and after: the same pose and the same camera in every row. All of it is rendered from the model itself. How a thing works today, and why, is in the [design decisions](../adr/README.md); a picture here stays as it was taken.

A new entry comes with the change it shows, at the top: what changed in a sentence or two, what was measured in a small table, and one picture named `YYYY-MM-topic.jpg`. `tools/progress-pictures.mjs` makes it: `YYYY-MM-topic.json` says which poses, layers and cameras its rows show, and the tool is run once on the model before the change and once after it. What a pull request already shows is linked from here with its picture, not told a second time.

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

## Muscles of the face, the jaw and the foot

The head was a plain form, and the foot lacked its short extensor, the muscles between its bones and the sheet under the sole. Now the head has the muscles that move the face and the jaw, with eyes, ears, nose and teeth, and the foot has all three ([ADR 45](../adr/45-face-eyes-and-ears.md)).

![The head from the front and the side and the sole of the foot, before and after: a smooth form becomes a head with its muscles, eyes and ears, and a pale sheet of tendon lies over the sole](2026-12-face-jaw-foot.jpg)

## Six real muscles of the trunk, in release 1.1.0

Latissimus, rectus abdominis and four deep muscles come from BodyParts3D 3.0 instead of being built from what lies around them: each of them, and what was measured, in [pull request #5](https://github.com/robin38n/human-muscle-rig/pull/5).

![The trunk before and after, from behind and in front: latissimus reaches the iliac crest in one clean sheet instead of ending above it in a ragged edge, and rectus abdominis stays wide below the navel](https://raw.githubusercontent.com/robin38n/human-muscle-rig/bed12969cce1d9b907f1b585a56185f54290034a/docs/img/pull-request/6-trunk-before-and-after.jpg)

## A female body, in release 1.1.0

A second figure with the same muscles, joints and motion, derived from the male one by published measures: [pull request #3](https://github.com/robin38n/human-muscle-rig/pull/3).

![The male and the female figure side by side, from the front and from the side](https://github.com/user-attachments/assets/dd028aa0-e36d-4136-a056-14c93342e241)

## The releases

The viewer as it was at [1.0.0](https://github.com/robin38n/human-muscle-rig/blob/v1.0.0/docs/img/viewer.jpg) and at [1.1.0](https://github.com/robin38n/human-muscle-rig/blob/v1.1.0/docs/img/viewer.jpg).
