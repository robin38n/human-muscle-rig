# Sources and licences

What the model is made from, under which terms, and where those terms were read (2026-11-12, checked again 2026-11-27 and 2026-12-18).

## BodyParts3D

The model's only third-party geometry.

| | |
|---|---|
| Publisher | Database Center for Life Science (DBCLS), distributed by the NBDC Life Science Database Archive |
| Data used | Release 4.0, "Polygon mesh data (Polygon reduction rate = 99% IS-A Tree)", DOI [10.18908/lsdba.nbdc00837-007](https://doi.org/10.18908/lsdba.nbdc00837-007), from the [download page](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html) |
| Pinned files | `isa_BP3D_4.0_obj_99.zip` (SHA-256 `ac7d9ab0b3d75b4c75445f0f39e3782f309bbb321d2191f449773107ae504793`, 142 717 267 bytes) and `isa_element_parts.txt` (SHA-256 `a3de74423f943b0d724ae8f59b3a817f87c423a544f8db98113b1980817cbeaf`). The build takes exactly these: `pipeline/sources.py` holds the checksums and stops if a downloaded file differs, so a file the archive replaced would not be used unnoticed. |
| Licence | CC BY 4.0, by the archive's [licence page](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html) ("Last updated : 2025/02/27"; read again 2026-12-04 and 2026-12-18, unchanged) |

The licence page, verbatim:

> The license for this database is specified in the Creative Commons Attribution 4.0 International.
> If you use data from this database, please be sure attribute this database as follows: "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International".

- The archive replaced `isa_BP3D_4.0_obj_99.zip` on 2026-11-27 (its Last-Modified; the entries are dated 2026-11-20), without a note in the database's update history: the same 2234 OBJ files, each now opening with a pointer to the licence page where the file of 2013 (SHA-256 `40665852…cd409e`, 142 903 898 bytes) had the older text, "…licensed under CC Attribution-Share Alike 2.1 Japan". The licence page and the README shipped with release 4.0 (dated 2025/02/27) say CC BY 4.0. `isa_element_parts.txt` is unchanged.
- Release 3.0 is not used: its README and its files still say CC BY-SA 2.1 JP. The muscles it has and 4.0 lacks are built by the pipeline ([ADR 2, D1](adr/02-founding-decisions-d1-to-d5.md)).
- The archive's terms of service forbid placing excessive load on it, so the build downloads the data once, on one connection, into a checksummed cache.
- The element IDs and concept names in `catalog/structures.yaml` are part of the database, under the same licence and credit.

## Latin names

The Latin names of the structures follow Terminologia Anatomica, 2nd edition (FIPAT). Its [front matter](https://cdn.dal.ca/content/dam/dalhousie/pdf/library/FIPAT/TA2/FIPAT-TA2-Front-Matter.pdf) says: "The individual terms in this terminology are within the public domain." The publication as a whole is CC BY-ND 4.0 and is not copied. Its reference is in the README.

## Tools

Blender (through the `bpy` module, GPL), OpenUSD (`usd-core`), glTF-Validator and glTF-Transform build and check the model and are not redistributed with it; their licences do not affect the licence of the generated assets.

## The viewer's build

A built viewer redistributes three.js, Svelte, clsx and the icons (MIT, ISC, Feather MIT), with their notices in its `licenses.md`; the typeface IBM Plex Sans (SIL OFL 1.1), with `assets/IBM-Plex-Sans-LICENSE.txt`; and meshoptimizer's decoder, which three.js bundles (MIT), with `assets/meshoptimizer-LICENSE.txt`.
