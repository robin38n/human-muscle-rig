# Sources and licences

What the model is made from, under which terms, and where those terms were read (2026-11-12, checked again 2026-11-27).

## BodyParts3D

The model's only third-party geometry.

| | |
|---|---|
| Publisher | Database Center for Life Science (DBCLS), distributed by the NBDC Life Science Database Archive |
| Data used | Release 4.0, "Polygon mesh data (Polygon reduction rate = 99% IS-A Tree)", DOI [10.18908/lsdba.nbdc00837-007](https://doi.org/10.18908/lsdba.nbdc00837-007), from the [download page](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html) |
| Pinned files | `isa_BP3D_4.0_obj_99.zip` (SHA-256 `40665852c49f218326590e204db91064a1ecfc3c6f8cbd7bbbcaac62c7cd409e`) and `isa_element_parts.txt` (SHA-256 `a3de74423f943b0d724ae8f59b3a817f87c423a544f8db98113b1980817cbeaf`). The build takes exactly these: `pipeline/sources.py` holds the checksums and stops if a downloaded file differs, so a file the archive replaced would not be used unnoticed. |
| Licence | CC BY 4.0, by the archive's [licence page](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html) ("Last updated : 2025/02/27"; read again 2026-12-04, unchanged) |

The licence page, verbatim:

> The license for this database is specified in the Creative Commons Attribution 4.0 International.
> If you use data from this database, please be sure attribute this database as follows: "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International".

- The OBJ files inside the 4.0 archive still open with the older text, "…licensed under CC Attribution-Share Alike 2.1 Japan". The archive dates from 2013 and was not made anew when the licence changed; the licence page it points to and the README shipped with release 4.0 (dated 2025/02/27) both say CC BY 4.0.
- Release 3.0 is not used: its README and its files still say CC BY-SA 2.1 JP. The muscles it has and 4.0 lacks are built by the pipeline (DESIGN D1).
- The archive's terms of service forbid placing excessive load on it, so the build downloads the data once, on one connection, into a checksummed cache.
- The element IDs and concept names in `catalog/structures.yaml` are part of the database, under the same licence and credit.

## The female body's numbers

The female figure (DESIGN §43) is BodyParts3D's geometry, reshaped; it has no other source of geometry. What was read elsewhere are single numbers, means of measurements, listed with their use in `rig/bodies/female.yaml`. No text, table, figure or mesh of a work is copied.

| Source | Numbers | Terms |
|---|---|---|
| ANSUR II: Gordon et al., *2012 Anthropometric Survey of U.S. Army Personnel*, NATICK/TR-15/007 (2014), and its two public data files, from [openlab.psu.edu](https://www.openlab.psu.edu/ansur2/) | lengths, breadths and heights: the ratio of the means of 586 women and 688 men of 20 to 30 years | "Approved for public release; distribution is unlimited" (the report's title page, read 2026-12-17) |
| Pelvic CT: [PMC11164820](https://pmc.ncbi.nlm.nih.gov/articles/PMC11164820/), [PMC12484652](https://pmc.ncbi.nlm.nih.gov/articles/PMC12484652/) | the pelvis's ratios | facts cited from the articles |
| Bellemare, Jeanneret, Couture, *Sex differences in thoracic dimensions and configuration*, Am J Respir Crit Care Med 168, 2003 | the rib cage's section | facts cited |
| Vertebral bodies and the femoral head: Int J Spine Surg 2020; [PMC12218285](https://pmc.ncbi.nlm.nih.gov/articles/PMC12218285/) | bone girths | facts cited |
| Janssen, Heymsfield, Wang, Ross, *Skeletal muscle mass and distribution in 468 men and women aged 18–88 yr*, J Appl Physiol 89, 2000; Riem et al., whole-body MRI of 24 women and 24 men, 2025/2026 | muscle volumes by region and group | facts cited |
| de Leva, *Adjustments to Zatsiorsky-Seluyanov's segment inertia parameters*, J Biomech 29, 1996 | a woman's segment masses and centres, as `rig/balance.yaml` takes a man's | facts cited |

Not used: statistical shape models of the rib cage and of the body, and segmentations of the Visible Human female. They would give her a better rib cage and pelvis; each comes under terms of its own, which have to be judged against this release first (the owner's decision).

## Latin names

The Latin names of the structures follow Terminologia Anatomica, 2nd edition (FIPAT). Its [front matter](https://cdn.dal.ca/content/dam/dalhousie/pdf/library/FIPAT/TA2/FIPAT-TA2-Front-Matter.pdf) says: "The individual terms in this terminology are within the public domain." The publication as a whole is CC BY-ND 4.0 and is not copied. Its reference is in the README.

## Tools

Blender (through the `bpy` module, GPL), OpenUSD (`usd-core`), glTF-Validator and glTF-Transform build and check the model and are not redistributed with it; their licences do not affect the licence of the generated assets.

## The viewer's build

A built viewer redistributes three.js, Svelte, clsx and the icons (MIT, ISC, Feather MIT), with their notices in its `licenses.md`; the typeface IBM Plex Sans (SIL OFL 1.1), with `assets/IBM-Plex-Sans-LICENSE.txt`; and meshoptimizer's decoder, which three.js bundles (MIT), with `assets/meshoptimizer-LICENSE.txt`.
