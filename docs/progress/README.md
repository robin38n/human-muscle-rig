# Progress in pictures

What one can see change on the model, by the release that brought it, newest first. All of it is rendered from the model itself. How a thing works today, and why, is in the [design decisions](../adr/README.md); a page here stays as it was written.

## Since the last release

- [The shade between the muscles](2026-12-shading.md): in the viewer it is worked out for every picture, fine and without smears.

## 1.2.0 (2026-12-27)

- [Shoulders and back with the arms raised](2026-12-shoulders.md): collarbone and shoulder blade turn as in a body and stay together, and the armpit hardly opens any more.
- [Examples as people do them](2026-12-better-examples.md): the squat, the lunge and the push-ups go all the way down, and in the crunch the feet stay on the floor.
- [Muscles of the face, the jaw and the foot](2026-12-face-jaw-foot.md): a head with its muscles, eyes and ears where a plain form was.

## 1.1.1 (2026-12-24)

- [The bent hip](2026-12-bent-hip.md): the muscle at its side stays beneath its band.

## 1.1.0 (2026-12-22)

- [Six real muscles of the trunk](https://github.com/robin38n/human-muscle-rig/pull/5): latissimus, rectus abdominis and four deep ones come from BodyParts3D 3.0.
- [A female body](https://github.com/robin38n/human-muscle-rig/pull/3): a second figure with the same muscles, joints and motion.
- [The viewer as it was](https://github.com/robin38n/human-muscle-rig/blob/v1.1.0/docs/img/viewer.jpg)

## 1.0.0 (2026-12-05)

- [The viewer as it was](https://github.com/robin38n/human-muscle-rig/blob/v1.0.0/docs/img/viewer.jpg)

## A new page

A page `YYYY-MM-topic.md` comes with the change it shows: what changed in a sentence or two, what was measured in a small table, and one picture, `YYYY-MM-topic.jpg`, before and after, the same pose and the same camera in every row. `tools/progress-pictures.mjs` makes the picture: `YYYY-MM-topic.json` says which poses, layers and cameras its rows show, and the tool is run once on the model before the change and once after it.

The page gets a line above, under "Since the last release"; at a release that heading becomes the version. What a pull request already shows gets the line alone, linked to it.
