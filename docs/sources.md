# Sources and licence verification

Record of what was checked at the primary source on 2026-11-12. This becomes the basis for `NOTICE.md`. Rows marked † were read at the source by a research agent and not re-read by me.

## BodyParts3D (DBCLS) — the model's only third-party geometry

| | |
|---|---|
| Publisher | Database Center for Life Science (DBCLS), distributed by the NBDC Life Science Database Archive |
| Licence page | https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html ("Last updated : 2025/02/27") |
| Download page | https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html |
| Data item used | "Polygon mesh data (Polygon reduction rate = 99% IS-A Tree)", DOI [10.18908/lsdba.nbdc00837-007](https://doi.org/10.18908/lsdba.nbdc00837-007) |

Licence page, verbatim:

> The license for this database is specified in the Creative Commons Attribution 4.0 International.
> If you use data from this database, please be sure attribute this database as follows: "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International".

The database's update history lists `2025/02/27 "License" is updated`. The README shipped with release 4.0 (`LATEST/README_e.html`, dated 2025/02/27) repeats the CC BY 4.0 text.

Files, as downloaded:

| File | Release | Bytes | SHA-256 |
|---|---|---|---|
| `LATEST/isa_BP3D_4.0_obj_99.zip` | 4.0 (2013) | 142,903,898 | `40665852c49f218326590e204db91064a1ecfc3c6f8cbd7bbbcaac62c7cd409e` |
| `20110915/BodyParts3D_3.0_obj_99.zip` | 3.0 (2011) | 134,113,358 | `2125f6d761b14ead4ee64f71713f56f3f0f29982693ff20aac63474470cb92f4` |

Saved copy of the licence page HTML: SHA-256 `35e86d5aaa24b3607f096c904c9a72d36cef4175639c3d125767db72c33ca343`.

### Stale notices

- Every OBJ inside the **4.0** zip still starts with the old text, "…licensed under CC Attribution-Share Alike 2.1 Japan", followed by the licence page URL above. The zip dates from 2013 and was not regenerated when the licence changed. The page it points to, the 4.0 README next to it and the registered data item all say CC BY 4.0, so I treat 4.0 as CC BY 4.0.
- The 4.0 README's "summary" link still points to the BY-SA 2.1 JP deed; the text around it says CC BY 4.0.
- The original site, lifesciencedb.jp/bp3d, still shows CC BY-SA 2.1 JP and says details follow the archive's licence page. Newer model versions exist only inside that web app (4.3, 5.x); they are not used.

### Release 3.0 is not used

Release 3.0 contains six muscles that 4.0 lacks (rectus abdominis, latissimus dorsi, internal oblique, transversus abdominis, quadratus lumborum, multifidus), but its README (`20110915/README_e.html`, dated 2013/04/11) and its OBJ headers still say CC BY-SA 2.1 JP, and the download page lists only 4.0 files. The model therefore uses release 4.0 only; the pipeline builds the missing muscles itself (decided 2026-11-15). The 3.0 zip in the table above was downloaded to compare the releases and is not an input of the build.

### Terms of use of the archive

The NBDC terms of service (prepared 2025-10-27) prohibit "acts placing excessive load on the Service". The server delivers roughly 45 kB/s per connection. The build therefore downloads once, on one connection, into a checksummed cache.

## Names and identifiers

| Source | Use | Terms |
|---|---|---|
| Terminologia Anatomica, 2nd ed. (FIPAT) | Latin names of individual structures | "The individual terms in this terminology are within the public domain." The publication as a whole is CC BY-ND 4.0, so the list is not copied wholesale. Its front matter asks that statements about terms being part of the standard cite: "FIPAT. Terminologia Anatomica. 2nd ed. FIPAT.library.dal.ca. Federative International Programme for Anatomical Terminology, 2019." (README carries it.) [Front matter](https://cdn.dal.ca/content/dam/dalhousie/pdf/library/FIPAT/TA2/FIPAT-TA2-Front-Matter.pdf), read 2026-11-27 |
| BodyParts3D element IDs and concept names | `catalog/structures.yaml`: for each structure, the element IDs (e.g. `FJ3152`) and concept names (e.g. `right hip bone`) of the parts it is made from | Part of the database, CC BY 4.0, covered by the credit; the file is MIT otherwise |
| Wikidata † | cross-check of English and Latin names, FMA and TA98 identifiers | CC0 |
| Foundational Model of Anatomy † | FMA numbers as cross-reference keys only (`fma` in the metadata, taken from BodyParts3D's own tables, `pipeline/metadata.py`) | no clear current licence statement found at the source (a registry lists CC BY 4.0, not read at the source), so names and definitions are not copied |

## Considered and not used

| Source | Terms found | Verdict |
|---|---|---|
| Z-Anatomy ([repo](https://github.com/Z-Anatomy/Models-of-human-anatomy)) | `License.txt`: "All the code and content shared by 'Z-Anatomy' is under Creative Commons Attribution-ShareAlike 4.0 International License". README credits bundled models under CC BY-NC-SA 4.0 and CC BY-NC 4.0. | ShareAlike, plus NonCommercial parts in the file |
| MakeHuman / MPFB2 ([LICENSE.md](https://github.com/makehumancommunity/mpfb2/blob/master/LICENSE.md)) | Assets "have been released under CC0 1.0 Universal"; code GPLv3 | Clean, but no muscles or skeleton. Fallback only |
| BodyParts3D copies on GitHub and Wikimedia Commons † | carry CC BY-SA 2.1 JP | Use the official archive instead |
| SMPL family, MyoSkeleton † | non-commercial research licences | Unusable |

## Tools (not redistributed with the assets)

Blender (GPL) via the `bpy` module, OpenUSD (`usd-core`), glTF-Validator, glTF-Transform. Tool licences do not affect the licence of the generated assets.

## The viewer's build

The one thing redistributed that is not the model: three.js, Svelte, clsx and the icons (MIT, ISC, Feather MIT) with their notices in its `licenses.md`; the typeface IBM Plex Sans (SIL OFL 1.1) with `assets/IBM-Plex-Sans-LICENSE.txt`; and meshoptimizer's decoder, which three bundles (MIT, Copyright 2016-2026 Arseny Kapoulkine), with `assets/meshoptimizer-LICENSE.txt` (commit 5dce204).
