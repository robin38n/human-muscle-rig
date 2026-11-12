# Sources and licence verification

Record of what was checked at the primary source on 2026-11-12. This becomes the basis for `NOTICE.md`. Rows marked † were read at the source by a research agent and not re-read by me.

## BodyParts3D (DBCLS) — the model's only third-party data source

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

### Open question: release 3.0

Release 3.0 is a complete écorché and contains six muscles that 4.0 lacks (rectus abdominis, latissimus dorsi, internal oblique, transversus abdominis, quadratus lumborum, multifidus). Its status is ambiguous:

- For CC BY 4.0: the licence page speaks of "this database" without naming a release, and 3.0 sits in the same archive directory tree.
- Against: `20110915/README_e.html` (dated 2013/04/11) and the 3.0 OBJ headers say CC BY-SA 2.1 JP, the download page lists only 4.0 files, and the archive's terms of service (Article 3.3) tie licence conditions to "the metadata of each data item".

Until DBCLS answers, 3.0 data is not used in anything published.

Draft inquiry (contact form: https://form2.jst.go.jp/s/contact_nbdc):

> Subject: BodyParts3D: does the CC BY 4.0 licence also cover the archived release 3.0?
>
> Dear DBCLS / NBDC team,
>
> the Life Science Database Archive licence page for BodyParts3D (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html, updated 2025/02/27) states that the database is licensed under CC BY 4.0. The archived release 3.0 at https://dbarchive.biosciencedbc.jp/data/bodyparts3d/20110915/ still ships a README and OBJ file headers that say CC BY-SA 2.1 Japan, and the OBJ headers inside isa_BP3D_4.0_obj_99.zip say the same.
>
> Could you confirm whether CC BY 4.0 applies to all BodyParts3D releases distributed through the archive, including BodyParts3D_3.0_obj_99.zip, or only to release 4.0?
>
> Background: I am building an open-source 3D anatomy model (code MIT, assets CC BY 4.0, with the attribution you specify) and would like to use a few muscles that exist only in release 3.0, for example rectus abdominis and latissimus dorsi.
>
> Thank you very much.

### Terms of use of the archive

The NBDC terms of service (prepared 2025-10-27) prohibit "acts placing excessive load on the Service". The server delivers roughly 45 kB/s per connection. The build therefore downloads once, on one connection, into a checksummed cache.

## Names and identifiers

| Source | Use | Terms |
|---|---|---|
| Terminologia Anatomica, 2nd ed. (FIPAT) | Latin names of individual structures | "The individual terms in this terminology are within the public domain." The publication as a whole is CC BY-ND 4.0, so the list is not copied wholesale. [Front matter](https://cdn.dal.ca/content/dam/dalhousie/pdf/library/FIPAT/TA2/FIPAT-TA2-Front-Matter.pdf) |
| Wikidata † | cross-check of English and Latin names, FMA and TA98 identifiers | CC0 |
| Foundational Model of Anatomy † | FMA numbers as cross-reference keys only | no clear current licence statement found, so names and definitions are not copied |

## Considered and not used

| Source | Terms found | Verdict |
|---|---|---|
| Z-Anatomy ([repo](https://github.com/Z-Anatomy/Models-of-human-anatomy)) | `License.txt`: "All the code and content shared by 'Z-Anatomy' is under Creative Commons Attribution-ShareAlike 4.0 International License". README credits bundled models under CC BY-NC-SA 4.0 and CC BY-NC 4.0. | ShareAlike, plus NonCommercial parts in the file |
| MakeHuman / MPFB2 ([LICENSE.md](https://github.com/makehumancommunity/mpfb2/blob/master/LICENSE.md)) | Assets "have been released under CC0 1.0 Universal"; code GPLv3 | Clean, but no muscles or skeleton. Fallback only |
| BodyParts3D copies on GitHub and Wikimedia Commons † | carry CC BY-SA 2.1 JP | Use the official archive instead |
| SMPL family, MyoSkeleton † | non-commercial research licences | Unusable |

## Tools (not redistributed with the assets)

Blender (GPL) via the `bpy` module, OpenUSD (`usd-core`), three.js (MIT, vendored in the viewer when it is built), glTF-Validator, glTF-Transform. Tool licences do not affect the licence of the generated assets.
