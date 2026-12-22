# 45. Face, eyes and ears

The full model has the muscles of expression and of the jaw, the eyes, the teeth and the cartilages of nose and ears. BodyParts3D 4.0 has the teeth, the hyoid bone, the tongue, the floor of the mouth, the muscles of the eye, the plates of the lids and the cartilages of the nose. Of the ear it has the skin alone, of the muscles of expression only the platysma, and no chewing muscle and no galea. No project looked at ships them under a permissive licence ([ADR 3](03-research-findings.md)). So a script makes what is missing between the source's bones and its skin, at the sizes studies have measured: `pipeline/sheets.py`, `pipeline/eyes.py` and `pipeline/ear.py`, with every number and the study behind it in `catalog/sheets.yaml`. The skin over it is made by `pipeline/detail.py` from `catalog/skin.yaml`. The foot's missing dorsal interossei, short toe extensor and plantar aponeurosis are laid in the same way.

## Muscles as sheets of fibres

- **A sheet is a few fibres.** Two to fourteen of them lie side by side, each given by a few points from its origin to its insertion, with the thickness along them and how deep they run between bone and skin. 29 sheets make 24 structures: four chewing muscles, 19 of expression and the galea. They are laid from the deepest outwards. Each keeps 0.2 mm off the bones and off the sheets before it, leaves room for skin and fat, and between those bounds bends as little as its points allow. So a muscle arises on the bone, crosses the hollows of the face and ends under the skin. It is a handful of numbers that can be held against a paper and changed in one line.
- **Not on the lattice,** as the trunk's generated muscles are ([ADR 8](08-geometry-weights-shading-and-x-ray.md)). There a structure needs three voxels of 1.25 mm to survive the smoothing, and most muscles of expression are 0.5 to 3 mm thick. For the same reason the muscles of the eye, the tongue and the small muscles of hand and foot keep the source's own surface.
- **Attachments** and the order of the layers follow a review ([von Arx et al. 2018](https://doi.org/10.61872/sdj-2018-09-442)). Their places on the source's bones and skin follow distances measured on cadavers and by ultrasound. The bellies of frontalis part 47 mm over the notch of the orbit ([Costin et al. 2015](https://doi.org/10.1097/IOP.0000000000000244)). Orbicularis oculi reaches 14 mm over, 12 mm under and 25 mm beside the rim of the orbit ([Costin et al. 2014](https://doi.org/10.1097/IOP.0000000000000027)). Occipitalis is 61 by 32 mm ([Jeon et al. 2015](https://doi.org/10.1007/s00276-015-1458-z)). The muscles of the mouth meet 15.8 mm beside and 1.5 mm under its corner ([Yi et al. 2026](https://doi.org/10.1097/PRS.0000000000012745)).
- **Thickness** is that of living adults by ultrasound where there is one: in men 1.04 mm for frontalis and 2.9 mm for corrugator ([Jaguś et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12737698/)), 3.7 to 5.0 mm for the ring of the upper lip ([Zhang et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4443063/)). No study gives one for risorius, nasalis, occipitalis and the auricular muscles. They take that of the nearest measured neighbour.
- **Volume** has been measured for the chewing muscles, by MRI of adults of 22 and 23 ([Zöchmeister et al. 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13617056/)). The source's man has less room for them. Temporalis and masseter fill what there is between bone and skin with 3.5 mm left for fat and skin, which is less than asked for over about half of their area, and his outline stays as it is. The pterygoids, between the bones, are as thick as asked and still come out at little more than a third:

| cm³ on one side | Men, 1.80 m | Male model, 1.72 m | Women, 1.70 m | Female model, 1.59 m |
|---|---|---|---|---|
| Temporalis | 63 | 22.6 | 47 | 17.3 |
| Masseter | 34 | 15.8 | 24 | 11.5 |
| Medial pterygoid | 13.3 | 4.5 | 8.2 | 3.2 |
| Lateral pterygoid | 10.4 | 4.1 | 7.0 | 3.0 |

- **Platysma is left out.** The source's own (FJ1587) is 3 mm thick, where ultrasound shows 0.5 mm at the jaw and 0.25 mm above it ([Kildal et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12597076/)), and shares 8 cm³ with the sternocleidomastoid and 1.8 cm³ with the collarbone. A sheet as thin as measured would be thinner than the 0.35 mm a sheet keeps at its borders, lie within the fat, and hide the muscles of the neck in the normal view.
- **Also left out:** the parotid gland and the fat pad of the cheek, as the model has no glands and its fat is a layer of the cover; the depressor supercilii, the incisive muscles and the small muscles of the nostril, which are not kept apart from corrugator, orbicularis oris and nasalis; the inside of the eye, which nothing shows.

## Eyes, teeth and cartilages

- **Eyes by formula.** The source's globe is 26.2 mm wide and its cornea 14.1 mm. Measured are 24.2 mm by CT ([Bekerman et al. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4238270/)) and 12.1 mm in men ([Alotaibi et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11970417/)). The model has a ball 23.8 mm wide and in front of it a cornea 12.1 mm wide with a radius of 7.8 mm. The iris and a pupil of 4 mm lie 0.3 mm over the ball, which has no clear cornea for them to lie behind. The eyes look straight ahead. They end in front where the source's do and stand as high as the margins of the lids ask, 3.7 mm over and 5.6 mm under the middle of the pupil ([Rana et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10371930/)). What the source fits to its larger globe, the muscles of the eye and the plates of the lids, is drawn in to this one.
- **Teeth, hyoid bone, tongue and floor of the mouth** are the source's own: 28 teeth, without wisdom teeth. The teeth belong to the bones.
- **Cartilages.** The source's cartilages of the nose stand up to 4.4 mm out of its own skin. They are drawn in along the way out of the body until they lie 1.7 mm under it. The cartilage of the ear is the form of the ear's skin drawn in by 0.9 mm, without the lobule, which has none.

## The skin's face

- **The source's own face.** Head, hands and feet take the source's skin on a lattice of 0.625 mm. Tried before: the smooth head of the lighter model, which has no face to lie over the muscles, and the lattice of 1.25 mm, which left the face coarse. Added are what the source has apart or lacks: ears and lips, the eye behind its lids, nostrils ([Kesterke et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4841054/) for the size of the nose) and the openings of the ears.
- **Lips, brows, nails, the white of the eye, iris and pupil** are parts of the skin's surface with cells and colours of their own, cut along smooth borders. The skin runs on over the eye half a millimetre in front of it. It stays one closed surface, and an app paints these parts like any structure.
- **No fat** lies under lids, lips, ears and nails, nor under the tip and the wings of the nose.
- **Her face** is his, carried ([ADR 43](43-female-body-derived-from-the-male.md)), with 35 places moved so that the distances between them have the ratios of women's faces to men's. The sheets go with the bones and the skin of the head, the chewing muscles towards women's share of the volume.

## The lighter model and motion

- **The lighter model keeps its smooth head,** the structure `head`. The muscles of expression alone have 22.6k triangles, half of that model's budget ([D5](02-founding-decisions-d1-to-d5.md)), and a face is a few pixels at the sizes it is meant for. The group of the head names the structures of the face as well, so an app that lights up "head" does so on both.
- **A head without a face for the full model** lies in files of its own, for an app that wants a quiet figure (`pipeline/plain.py`): the smooth form once beneath the cover and once as skin that runs on into the skin of the neck, on the same skeleton and palette. `plain` in `catalog/skin.yaml` lists what it stands for, which an app leaves out while it shows.
- **The whole face follows the joint of the head.** There is no joint for the jaw and no expression: the mouth stays closed and the eyes open. A muscle of the face can be highlighted, not contracted.

## Known limits

- The chewing muscles have 34 to 46 % of the volumes measured, the female model's 37 to 48 %. In the foot the plantar aponeurosis is at most 1.9 mm thick, of the 3.1 mm measured, as the sole leaves no more room.
- The globe with its cornea is 25.0 mm long, measured are 23.5 mm: a ball and a cornea of the measured widths come out longer than an eye.
- (*) Between the lids the eye shows 20.6 mm wide in men's 28.6 mm from corner to corner, as skin fills the corners, and 5.5 mm over and 4.9 mm under the middle of the pupil, so the upper lid covers less of the iris than the lower.
- (*) A third of the lids' plates lies inside the eye, up to 2.5 mm deep, since they are drawn in under the skin after they were fitted to the globe.
- Where a muscle fills the space between two bones, its ends reach into them: 5 % of the medial pterygoid lies in the mandible, up to 5 mm deep, and 13 and 18 % of the third and fourth dorsal interosseous of the foot in the metatarsals.
- The hollows before and behind the masseter, where the fat pad and the parotid gland lie, are empty under the skin.
- The forms are one man's. Muscles that differ between people or are missing in some, such as risorius, are always there, and both sides are alike.
