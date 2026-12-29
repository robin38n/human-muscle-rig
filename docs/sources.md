# Sources and licences

What the model is made from, under which terms, and where those terms were read (2026-11-12, checked again 2026-11-27, 2026-12-18 and 2026-12-22).

## BodyParts3D

The model's only third-party geometry.

| | |
|---|---|
| Publisher | Database Center for Life Science (DBCLS), distributed by the NBDC Life Science Database Archive |
| Data used | Release 4.0, "Polygon mesh data (Polygon reduction rate = 99% IS-A Tree)", DOI [10.18908/lsdba.nbdc00837-007](https://doi.org/10.18908/lsdba.nbdc00837-007), from the [download page](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html) |
| Pinned files | `isa_BP3D_4.0_obj_99.zip` (SHA-256 `ac7d9ab0b3d75b4c75445f0f39e3782f309bbb321d2191f449773107ae504793`, 142 717 267 bytes) and `isa_element_parts.txt` (SHA-256 `a3de74423f943b0d724ae8f59b3a817f87c423a544f8db98113b1980817cbeaf`). The build takes exactly these: `pipeline/sources.py` holds the checksums, so a file the archive replaced is not used unnoticed; it then takes the unchanged copy attached to [release 1.1.0](https://github.com/robin38n/human-muscle-rig/releases/tag/v1.1.0). |
| Also used | Release 3.0, "Organ ID-specific polygon mesh data 2 (Polygon reduction rate = 99.0%)", from its [folder of the archive](https://dbarchive.biosciencedbc.jp/data/bodyparts3d/20110915/README_e.html): what 4.0 lacks of the trunk, the rectus abdominis, latissimus dorsi, internal oblique, transversus abdominis, quadratus lumborum, multifidus and inguinal ligament (their files are named by FMA ID in `catalog/structures.yaml`), and the bones and muscles both releases have, by which `pipeline/older.py` carries those onto 4.0 ([ADR 2](adr/02-trunk-muscles-from-release-3.md)) |
| Its pinned files | `BodyParts3D_3.0_obj_99.zip` (SHA-256 `5ca7f9c4e1663174dfedc8d5a4e8f7efdc7779fd3df307c2c85a4f768ccc5edc`, 134 338 019 bytes) and `parts_list_e.txt` (SHA-256 `824a34ed939a53375037d0d68b88ad2b63b1f0ae15a585632af2a63c2ab2e4af`) |
| Licence | CC BY 4.0, by the archive's [licence page](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html) ("Last updated : 2025/02/27"; read again 2026-12-04, 2026-12-18 and 2026-12-22, unchanged) and by the README of each release |

The licence page, verbatim:

> The license for this database is specified in the Creative Commons Attribution 4.0 International.
> If you use data from this database, please be sure attribute this database as follows: "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International".

- The archive replaced `isa_BP3D_4.0_obj_99.zip` on 2026-11-27 (its Last-Modified; the entries are dated 2026-11-20), without a note in the database's update history: the same 2234 OBJ files, each now opening with a pointer to the licence page where the file of 2013 (SHA-256 `40665852…cd409e`, 142 903 898 bytes) had the older text, "…licensed under CC Attribution-Share Alike 2.1 Japan". The licence page and the README shipped with release 4.0 (dated 2025/02/27) say CC BY 4.0. `isa_element_parts.txt` is unchanged.
- Release 3.0 said CC BY-SA 2.1 JP in its README and its files until the archive replaced them on 2026-12-08 (their Last-Modified; the entries of the mesh archive are dated 2026-11-26), without a note in the update history. Read on 2026-12-22, the README says CC BY 4.0 and asks for the credit "BodyParts3D, Copyright© The Database Center for Life Science, licensed under CC BY 4.0"; the date printed in it is still 2013/04/11. Each of the 934 OBJ files opens with "# Wavafront OBJ file of BodyParts3D" and names no licence. The licence page names no release; the download page lists the files of 4.0 only.
- The archive's terms of service forbid placing excessive load on it, so the build downloads the data once, on one connection, into a checksummed cache.
- The element IDs and concept names in `catalog/structures.yaml` are part of the database, under the same licence and credit.

## Latin names

The Latin names of the structures follow Terminologia Anatomica, 2nd edition (FIPAT). Its [front matter](https://cdn.dal.ca/content/dam/dalhousie/pdf/library/FIPAT/TA2/FIPAT-TA2-Front-Matter.pdf) says: "The individual terms in this terminology are within the public domain." The publication as a whole is CC BY-ND 4.0 and is not copied. Its reference is in the README.

English and Latin names are cross-checked against Wikidata by FMA ID. The German ones are curated, as Wikidata has under half of them.

## Tools

Blender (through the `bpy` module, GPL), OpenUSD (`usd-core`), glTF-Validator and glTF-Transform build and check the model and are not redistributed with it; their licences do not affect the licence of the generated assets.

## The viewer's build

A built viewer redistributes three.js, Svelte, clsx and the icons (MIT, ISC, Feather MIT), with their notices in its `licenses.md`; the typeface IBM Plex Sans (SIL OFL 1.1), with `assets/IBM-Plex-Sans-LICENSE.txt`; and meshoptimizer's decoder, which three.js bundles (MIT), with `assets/meshoptimizer-LICENSE.txt`.

## The lines of the muscles

What `rig/muscles.yaml` goes by. The places are on the model's own muscles and bones, chosen within the breadth of each muscle so that it pulls the way anatomy describes and about as far from the joint as measured. The forces of two published models are taken over, changed as the table says, and their licences stand there. Of all other papers here only single measured numbers are used, none of their text, tables or pictures.

| Where | Measured | Source |
|---|---|---|
| strength at hip, knee and ankle | the greatest forces in a model of young adults, brought down where a joint would turn harder than a young man's | [IEEE Trans Biomed Eng 2016;63:2068](https://doi.org/10.1109/TBME.2016.2586891), by Rajagopal and others; the model is under the [MIT licence](https://simtk.org/projects/full_body) |
| strength at the shoulder joint | the greatest forces in a model of it, all times 0.5 for the same reason. That the parts of the deltoid share their sum as 10 to 14 to 7 from front to rear is a choice of this project | [Front Neurorobot 2019;13:90](https://doi.org/10.3389/fnbot.2019.00090), © 2019 Seth, Dong, Matias and Delp, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| how hard a young man's joints turn, in Nm | the youngest group of men between 20 and 80: arm raised to the side 60, to the front 63, lowered 90 and 92, turned in 59, out 36; elbow bent 70, straightened 53; hip bent 184, straightened 326, opened 185, closed 217; knee bent 132, straightened 242; wrist bent 24, lifted 13; foot lifted 40, lowered 142; trunk straightened 336, bent 147. The forces of the trunk's muscles are chosen by it | [Acta Physiol 2009;197 Suppl 673](https://doi.org/10.1111/j.1748-1716.2009.02022.x) |
| trunk | the rectus abdominis pulls 8.5 to 9.8 cm before the discs of the loins, the erector spinae 5.2 to 6.4 behind them and up to a tenth less in a bend of 45 | [Clin Biomech 2005;20:242](https://doi.org/10.1016/j.clinbiomech.2004.10.009), [Spine J 2003;3:363](https://doi.org/10.1016/S1529-9430(03)00140-2) |
| shoulder | which parts of deltoid, chest, latissimus and cuff raise the arm, lower it and take it across, by its height | [J Anat 2008;213:383](https://doi.org/10.1111/j.1469-7580.2008.00965.x), [J Shoulder Elbow Surg 1997;6:429](https://doi.org/10.1016/S1058-2746(97)70049-1) |
| elbow | the lever arm of each muscle that passes it changes by a third or more over its bend | [J Biomech 1995;28:513](https://doi.org/10.1016/0021-9290(94)00114-J) |
| wrist | what moves it pulls 1 to 2 cm from its axis | [J Biomech 1996;29:331](https://doi.org/10.1016/0021-9290(95)00055-0) |
| hip | standing, the gluteus maximus pulls 7.9 cm behind the axis, the hamstrings 6.1, most at a bend of 35, and the adductor magnus 1.5, most at 75 | [J Biomech 1985;18:129](https://doi.org/10.1016/0021-9290(85)90005-3) |
| knee | the tendon below the kneecap passes 4 to 6 cm before the axis; it has 1.27 times the force of the quadriceps at a bend of 30, and 0.7 times at 90 and 120 | [J Biomech 2004;37:785](https://doi.org/10.1016/j.jbiomech.2003.09.010), [J Orthop Res 1984;2:49](https://doi.org/10.1002/jor.1100020108) |

## How hard the muscles work

What `rig/work.yaml` and `pipeline/work.py` go by. Friction, the costs of leaning on something, the way of the collarbone and the distance at which skin touches are choices of this project.

| What | Measured | Source |
|---|---|---|
| the rule by which muscles share a load | the least sum of the cubes of force over section, by how much sooner a muscle tires the harder it pulls | [J Biomech 1981;14:793](https://doi.org/10.1016/0021-9290(81)90035-X) |
| `strength` | after four years of training men had 1.60 times the torque of untrained ones at the knee and 1.41 times the section of muscle; students of sport turned one arm back with 106 Nm and up with 83, 1.15 and 1.32 times those above. Somebody who trains lies at 1.25 | [J Appl Physiol 2020;128:1000](https://doi.org/10.1152/japplphysiol.00224.2019), [Biomechanics 2025;5:49](https://doi.org/10.3390/biomechanics5030049) |

## The limits of the joints

What the ranges and rules of `rig/limits.yaml` go by, in degrees unless it says otherwise.

| Rule | Measured | Source |
|---|---|---|
| `hamstrings` | a straight leg raised to 88 ± 9 untrained, 130 to 155 by dancers, 122 to 182 by gymnasts, all with the pelvis' tilt in it; 98 ± 19 with the pelvis held | [PeerJ 2020;8:e9237](https://doi.org/10.7717/peerj.9237), [J Sports Sci Med 2014;13:105](https://pmc.ncbi.nlm.nih.gov/articles/PMC3918545/), [Phys Sportsmed 2024;52:200](https://doi.org/10.1080/00913847.2023.2215775) |
| `rectus_femoris` | lying on the front the knee bends to 134 (100 to 158); a knee bent 80 costs 9 of the hip's way back | [Int J Sports Phys Ther 2023;18:368](https://doi.org/10.26603/001c.73190), [J Orthop Sports Phys Ther 2000;30:307](https://doi.org/10.2519/jospt.2000.30.6.307), the slope [J Biomech 2007;40:2628](https://doi.org/10.1016/j.jbiomech.2006.12.017) |
| `hip_extension` | straight back 9 ± 5, nobody past 35; the back leg of dancers in a split 31 ± 7 and 43 ± 13, opened 26 to 30 and turned out 27 | [Acta Orthop Scand 1982;53:205](https://doi.org/10.3109/17453678208992202), [Am J Sports Med 2011;39:557](https://doi.org/10.1177/0363546510386002) |
| `hip_abduction` | 39 ± 7 (15 to 55); dancers' side split 72 with the hip bent 62 to 73 | the same two |
| `hip_adduction`, `hip_rotation` | the capsule alone, by the hip's bend: drawn in 4 at −12, 32 at 60, 11 at 112; inward 36 at 30, 10 at 112; outward 15 at −12, 48 at 112 | [J Biomech 2015;48:3803](https://doi.org/10.1016/j.jbiomech.2015.09.002) |
| `knee_rotation` | 23 out and 10 in with the knee bent 5; 45 and 25 from 30 to 90 | [Am J Sports Med 1983;11:152](https://doi.org/10.1177/036354658301100308) |
| `calf` | 4 ± 8 with a straight knee, 21 ± 9 from a bend of 20 on; under the body's weight 25 ± 7 and 39 ± 7 | [BMC Musculoskelet Disord 2014;15:246](https://doi.org/10.1186/1471-2474-15-246) |
| `belly` | the model's own: a thigh lies 17 mm in the belly at 130, 31 at 140, 44 at 150 | "limits hold" |
| `arm_lift` | straight behind 61 ± 14, swimmers 91 ± 10; back from the side 40 ± 6, across the chest 154 ± 7 | [NASA RP-1024](https://ntrs.nasa.gov/citations/19790003563), [Front Psychol 2019;10:478](https://doi.org/10.3389/fpsyg.2019.00478) |
| `arm_turn` | out to the side 90 ± 22 in and 118 ± 21 out, in front 49 ± 19 and 120 ± 12, swimmers 132 ± 12 out; overhead the head of the humerus is held | [J Shoulder Elbow Surg 2005;14:602](https://doi.org/10.1016/j.jse.2005.05.003), [Surg Radiol Anat 2014;36:755](https://doi.org/10.1007/s00276-014-1257-y) |
| `triceps` | the arm goes up 191 with a straight elbow and 143 with a bent one | NASA RP-1024 |
| `blade_up`, `blade_shrug`, `blade_forward` | the blade turns up 39 from hanging to overhead; from hanging to 150 the shoulder's lowest place goes from 14 below to 27 above, its foremost from 30 to 3 | [J Bone Joint Surg Am 2009;91:378](https://doi.org/10.2106/JBJS.G.01483), [J Biomech 2007;40:86](https://doi.org/10.1016/j.jbiomech.2005.11.010) |
| `shoulder_shrug` | with the arm hanging the collarbone can be pushed up 25 ± 5 and the shoulder lowered by 14; the blade that glides up takes from the same way | [JSES Int 2023;7:151](https://doi.org/10.1016/j.jseint.2022.09.014), [J Biomech 2007;40:86](https://doi.org/10.1016/j.jbiomech.2005.11.010) |
| `wrist`, `fist`, `fingers_back` | each bend is widest near the middle of the other; a fist takes 27 % of the wrist's flexion; a wrist 80 back takes 6 to 18 of the fingers' way back | [Clin Biomech 2005;20:177](https://doi.org/10.1016/j.clinbiomech.2004.10.002), [J Hand Surg Am 2008;33:1287](https://doi.org/10.1016/j.jhsa.2008.04.034), [Hand 2019;14:259](https://doi.org/10.1177/1558944717736823) |
| `spine_turn`, `neck_turn` | a joint bent to its end turns less; with the chin on the chest 44 of the neck's 84 are left, most of them at the skull | [Man Ther 2008;13:300](https://doi.org/10.1016/j.math.2007.01.016), [2004;9:197](https://doi.org/10.1016/j.math.2004.04.004) and [2011;16:167](https://doi.org/10.1016/j.math.2010.10.002) |

- **Spine and neck:** a lumbar spine turns 4 to 5 to a side in all, 11 at most (Acta Orthop Scand Suppl 212, 1985; 1.2 to 1.7 a level, [Eur Spine J 2007;16:1867](https://doi.org/10.1007/s00586-007-0373-3)), and the chest 25 ± 5 ([Spine 2012;37:E1318](https://doi.org/10.1097/BRS.0b013e318267254b)). Of a neck's 70, 38 lie between the skull and the second vertebra ([Spine 2004;29:2826](https://doi.org/10.1097/01.brs.0000147806.31675.6b)).
- **Arm behind the body:** passive 73 ± 12 beside the 61 ± 14 and 91 ± 10 above, all with the blade held apart. No measurement of a hang behind the body was found, and none by direction for an arm raised behind the plane of the shoulders.
- **A relaxed hang:** no measurement was found. How far it draws the shoulders up is derived from how far a hanging arm's shoulder can be pushed up (25 ± 5), from the 12 that are left of it with the arm overhead (J Biomech 2007, as above) and from photographs.

The studies of how collarbone and blade turn with the arm are named in `rig/joints.yaml` (`girdle`), those of the muscles' volumes in `catalog/` and `rig/bodies/`.
