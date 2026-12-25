# The female body

For an app that shows a woman, or both bodies: what the two share, what each has of its own, and how motion gets from one to the other.

She has a full set of files of her own, `human-muscle-rig.female.glb`, `human-muscle-rig.female.json` and so on, described by her own metadata, which says `"body": "female"` (the male figure's leaves `body` out). Every recipe of these pages works on her unchanged: load her metadata and take the paths and numbers from it.

| The same on both bodies, by name or number | Each body's own: take it from its metadata |
|---|---|
| structure ids, names and groups, palette layout and cells, but `mammary_gland` and its group `breast`, hers alone | joint positions and the axes of some rotations |
| face indices in the full model's four underlying layers (`bones`, `muscles`, `connective`, `shell`) | face indices in `skin`, `fat` and the lighter model, the lighter model's structures (`structures[].variants`) and its `patches` |
| joint names and tree, `dof` names, `limits`, drivers | anchors' offsets, the balance's masses, the equipment's sizes and places |
| the names of the example poses and clips | their rotations, root translations and holds, and every baked frame |

Over the pectorals her skin and the chest's fat rise into breasts with the gland inside ([Fat](skin-and-face.md#fat)); the lighter model and the four layers beneath the cover have none. Her joints have the male figure's ranges.

## Motion belongs to a body

A clip baked for one misses its bars, floor and balance on the other, as their arms, hips and equipment differ, and the two keys of the skeleton ([`compatibility`](versions.md#the-key-of-the-skeleton)) differ to say so. Bake your motion for each body you show and choose by the figure:

```sh
uv run python -m pipeline motion my-poses.json                 # the male body: build/motion/my-poses/
uv run python -m pipeline motion my-poses.json --body female   # the female body: build/female/motion/my-poses/
```

The file is written once, on the male body. For the female one the pipeline carries it first: the equipment at her size (a bar or ring as thick as it was), and the angles changed by a degree or two so that hands, feet and weight lie where they did. The `motion.json` it writes is the carried file, marked `"body": "female"`; `pipeline carry my-poses.json --body female` writes that alone, to be changed by hand and baked as it is. An app that places poses itself uses the motion file of the figure it shows, and does not place a file of one body on the other. Muscle roles (`use`) are by structure and hold for both.
