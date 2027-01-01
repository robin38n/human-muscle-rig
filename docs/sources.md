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
- The mesh of the latissimus dorsi falls away beneath the trapezius. Its upper edge goes on there from the seventh thoracic vertebra, almost level, across the lower corner of the shoulder blade, as A. Thomson describes the muscle in [A Handbook of Anatomy for Art Students](https://archive.org/details/b20410475) (Oxford 1896, public domain); the exact line (`hem` in `catalog/structures.yaml`) is a choice of this project. So is the room that the muscle has at rest above the ribs and the deep muscles (`stands_out`), which the source does not have.

## Latin names

The Latin names of the structures follow Terminologia Anatomica, 2nd edition (FIPAT). Its [front matter](https://cdn.dal.ca/content/dam/dalhousie/pdf/library/FIPAT/TA2/FIPAT-TA2-Front-Matter.pdf) says: "The individual terms in this terminology are within the public domain." The publication as a whole is CC BY-ND 4.0 and is not copied. Its reference is in the README.

English and Latin names are cross-checked against Wikidata by FMA ID. The German ones are curated, as Wikidata has under half of them.

## Tools

Blender (through the `bpy` module, GPL), OpenUSD (`usd-core`), glTF-Validator and glTF-Transform build and check the model and are not redistributed with it; their licences do not affect the licence of the generated assets.

## The viewer's build

A built viewer redistributes three.js, Svelte, clsx and the icons (MIT, ISC, Feather MIT), with their notices in its `licenses.md`; the typeface IBM Plex Sans (SIL OFL 1.1), with `assets/IBM-Plex-Sans-LICENSE.txt`; and meshoptimizer's decoder, which three.js bundles (MIT), with `assets/meshoptimizer-LICENSE.txt`.

## Papers

The papers from here on are references: they say where a number comes from, so that anyone can check it. None of their text, tables or pictures is used, only measured values, facts of anatomy, methods and formulas. Copyright doesn't cover these, so a paper's licence puts no terms on the model. What is taken over under a licence stands in [NOTICE.md](../NOTICE.md).

## The lines of the muscles

What `rig/muscles.yaml` goes by. The places are on the model's own muscles and bones, chosen within the breadth of each muscle so that it pulls the way anatomy describes and about as far from the joint as measured. The forces of two published models are taken over, changed as the table says, and their licences stand there.
| Where | Measured | Source |
|---|---|---|
| strength at hip, knee and ankle | the greatest forces in a model of young adults, brought down where a joint would turn harder than a young man's | [IEEE Trans Biomed Eng 2016;63:2068](https://doi.org/10.1109/TBME.2016.2586891), by Rajagopal and others; the model is under the [MIT licence](https://simtk.org/projects/full_body) |
| strength at the shoulder joint | the greatest forces in a model of it, all times 0.5 for the same reason, but for the three muscles of the next row. That the parts of the deltoid share their sum as 10 to 14 to 7 from front to rear is a choice of this project | [Front Neurorobot 2019;13:90](https://doi.org/10.3389/fnbot.2019.00090), © 2019 Seth, Dong, Matias and Delp, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| biceps, brachialis, coracobrachialis and triceps beside each other | the brachialis has 1.17 and 1.76 times the section of the biceps; the coracobrachialis 0.10 of that of the deltoid, in both studies that have the two; the long head of the triceps 0.26 of the deltoid's and 0.41 of the other two heads'. Their sums follow from how hard the elbow turns | [J Biomech 1991;24:615](https://doi.org/10.1016/0021-9290(91)90294-W), [J Biomech 2000;33:943](https://doi.org/10.1016/S0021-9290(00)00051-8), [J Biomech 2007;40:742](https://doi.org/10.1016/j.jbiomech.2006.11.011) |
| how hard a young man's joints turn, in Nm | the youngest group of men between 20 and 80: arm raised to the side 60, to the front 63, lowered 90 and 92, turned in 59, out 36; elbow bent 70, straightened 53; hip bent 184, straightened 326, opened 185, closed 217; knee bent 132, straightened 242; wrist bent 24, lifted 13; foot lifted 40, lowered 142; trunk straightened 336, bent 147; each at the angle at which it is greatest. The forces of the trunk's muscles are chosen by it | [Acta Physiol 2009;197 Suppl 673](https://doi.org/10.1111/j.1748-1716.2009.02022.x) |
| trunk | the rectus abdominis pulls 8.5 to 9.8 cm before the discs of the loins, the erector spinae 5.2 to 6.4 behind them and up to a tenth less in a bend of 45 | [Clin Biomech 2005;20:242](https://doi.org/10.1016/j.clinbiomech.2004.10.009), [Spine J 2003;3:363](https://doi.org/10.1016/S1529-9430(03)00140-2) |
| shoulder | which parts of deltoid, chest, latissimus and cuff raise the arm, lower it and take it across, by its height | [J Anat 2008;213:383](https://doi.org/10.1111/j.1469-7580.2008.00965.x), [J Shoulder Elbow Surg 1997;6:429](https://doi.org/10.1016/S1058-2746(97)70049-1) |
| elbow | the lever arm of each muscle that passes it changes by a third or more over its bend; that of the brachialis is 0.66 times the biceps' on average, and 0.55 times where each is longest | [J Biomech 1995;28:513](https://doi.org/10.1016/0021-9290(94)00114-J), [Hum Mov Sci 1998;17:201](https://doi.org/10.1016/S0167-9457(97)00030-4), [J Biomech 2000;33:943](https://doi.org/10.1016/S0021-9290(00)00051-8) |
| wrist | what moves it pulls 1 to 2 cm from its axis | [J Biomech 1996;29:331](https://doi.org/10.1016/0021-9290(95)00055-0) |
| hip | standing, the gluteus maximus pulls 7.9 cm behind the axis, the hamstrings 6.1, most at a bend of 35, and the adductor magnus 1.5, most at 75 | [J Biomech 1985;18:129](https://doi.org/10.1016/0021-9290(85)90005-3) |
| knee | the tendon below the kneecap passes 4 to 6 cm before the axis; it has 1.27 times the force of the quadriceps at a bend of 30, and 0.7 times at 90 and 120 | [J Biomech 2004;37:785](https://doi.org/10.1016/j.jbiomech.2003.09.010), [J Orthop Res 1984;2:49](https://doi.org/10.1002/jor.1100020108) |

## Attachments and load in the regional muscle model

The entries of [rig/tissue.yaml](../rig/tissue.yaml) select bones, tendons and shared sheets on the figure. The contact surfaces come from BodyParts3D. A named attachment does not imply that its footprint was measured on this body. The distances used to select points are in metres.

| Entry | Anatomical evidence | Interpretation on this model |
|---|---|---|
| Continuity of the long head of biceps brachii and coracobrachialis | [BodyParts3D 4.0](#bodyparts3d), FJ1478 and FJ1488. Each source mesh has one connected component. | Where structures overlap, use the depth in the source meshes to break the tie along a lost section. This gives no measurement of tendon thickness. |
| `short` at the elbow | Gray, *Anatomy of the Human Body* (1918), describes the origins of brachialis and medial triceps and divides the lateral supracondylar ridge between brachioradialis (upper two thirds) and extensor carpi radialis longus (lower third). | The end of an origin is measured from the joint on this humerus. Tissue touching the shaft beyond it can slide. |
| `septum` | Gray, *Anatomy of the Human Body* (1918): the medial head of the triceps also arises from the medial border of the humerus and from the back of the medial intermuscular septum along its whole length. That septum runs down the supracondylar ridge to the medial epicondyle. | The septum is not in the model. Where the muscle looks forwards within the given distance of that edge, and not across the bone, it is fixed. The distance is a choice on the mesh. |
| `below` at the elbow | Bernholt et al., *Orthopaedic Journal of Sports Medicine* 8(10), 2020, and Frangiamore et al., *American Journal of Sports Medicine* 46, 687–694, 2018, each studied ten elbows. The ligament footprints start 5.6 mm below the lateral epicondyle and 8.5 mm below the medial one. | These are bounds on origins beside the ligaments. Extensor carpi radialis brevis extends farther. |
| `triceps_medial` | Barco et al., *JSES Open Access* 1, 98–103, 2017, and Negrao et al., *Skeletal Radiology* 49, 1057–1067, 2020, describe a deep insertion on the olecranon as well as a shared tendon. The studies examined ten and twelve arms respectively. | The medial head attaches to the ulna and to the other heads. Its area here follows the mesh. |
| `biceps_femoris_short` | Gray, *Anatomy of the Human Body* (1918): the aponeurosis of the long head receives the fibres of the short one, and its tendon is inserted into the head of the fibula. | The short head ends in the long one, without a tendon of its own. |
| `sheet`, `upto`, `tip` and `grown` | Gray describes the ulnar attachments of the wrist flexor and extensor, the common extensor tendon and septa, the two heads of the biceps separating 7.5 cm above the elbow, and a shared origin of semitendinosus and long biceps femoris for 7.5 cm. | Which tissues are joined follows that anatomy. Where the sheet is missing the gap is bridged. Reach across a gap, the fraction fixed to a shaft and the distances from the centre of a joint are modelling choices. |
| `grown` at the scapula | Gray, *Anatomy of the Human Body* (1918), describes subscapularis on the costal surface, infraspinatus in the infraspinous fossa and a sheet between subscapularis and teres major. | The two muscles on opposite faces of the blade have no shared origin through the bone. The connection to teres major is kept separately. |
| `heights` | Gray places the deltoid insertion near midshaft, iliacus at the lesser trochanter and the end of the short biceps femoris origin 5 cm above the condyle. Sartorius, gracilis and semitendinosus insert below the tibial condyle. Mozdzen et al., *Annals of Anatomy* 266, 152845, 2026, give widths of 7 to 24 mm. | The intervals select the corresponding part of each bone on the figure. The width of a footprint and its distance from the joint are different quantities. |

The [material and load choices](muscle-mechanics.md#how) distinguish reference measurements from parameters of the solver. The under-skin pressure in Bates is used as an assumption between muscles. The biceps moment arm in Murray is a comparison for the reference load. Neither measures the force of a muscle on this figure.

## How hard the muscles work

What `rig/work.yaml` and `pipeline/work.py` go by. Friction, the costs of leaning on something, the way of the collarbone and the distance at which skin touches are choices of this project.

| What | Measured | Source |
|---|---|---|
| the rule by which muscles share a load | the least sum of the cubes of force over section, by how much sooner a muscle tires the harder it pulls, each muscle by its volume: the oxygen that muscles of the arm used followed a rule with their mass in it better than one of force over section alone | [J Biomech 1981;14:793](https://doi.org/10.1016/0021-9290(81)90035-X), [J Biomech 2006;39:758](https://doi.org/10.1016/j.jbiomech.2004.11.034) |
| `fibre` | the best length of the fibres, in metres, shortened with the body for the female one: at the hip, the knee and the ankle those of the model of young adults above; from the shoulder to the hand those of a model of the arm, gathered from studies of the dead; rectus abdominis 0.283, erector spinae 0.064 to 0.142, quadratus lumborum 0.056 to 0.085. That the others have 0.7 of their line's length, as those above without a long tendon do on average, is a choice of this project | [IEEE Trans Biomed Eng 2016;63:2068](https://doi.org/10.1109/TBME.2016.2586891), [Ann Biomed Eng 2005;33:829](https://doi.org/10.1007/s10439-005-3320-7), [J Biomech 2001;34:371](https://doi.org/10.1016/S0021-9290(00)00202-5) |
| `fastest` | the speed at which fibres have no force left in the model of young adults above | [IEEE Trans Biomed Eng 2016;63:2068](https://doi.org/10.1109/TBME.2016.2586891) |
| force by length and by speed | the curves of a fibre | [Ann Biomed Eng 2016;44:2922](https://doi.org/10.1007/s10439-016-1591-9) |
| `best` | hip, knee and ankle turn hardest at one angle and lose force on both sides of it. In seven men and seven women the hip bent hardest at -12 and -20, the knee straightened at 65 and 73 and bent at 30 and 36, the foot was lowered at 23 and 24 and lifted at -11 and -17. The postures are fitted to the mean of both, on the model's own lines. The hip straightens as measured, at 53 and 71, without a value for the gluteus maximus and the adductor magnus. The other muscles of hip and knee are at their best when standing, and the pectineus has the fibres of the adductor brevis beside it, both choices of this project; muscles without a value pull alike at any length | [J Biomech 2007;40:3105](https://doi.org/10.1016/j.jbiomech.2007.03.022) |
| `give`, `least` | choices of this project: a tendon 5 % longer or shorter than thought widens the curve, and a muscle never loses more than 0.7 of its force | |
| `tissue` at hip, knee and ankle | the torque with which ten relaxed people's joints pulled back by the angles of all three. Studies and people differ by a third, and somebody who trains reaches further, so this project takes no more than 40 Nm at hip and knee, 30 at the ankle, and for the female body 0.77, as weight times stature | [J Biomech 1999;32:539](https://doi.org/10.1016/S0021-9290(99)00009-3) |
| `tissue` of the lower back | at the end of its bend it carries 120 Nm in men and 77 in women without the muscles; that it grows with the bend by e to the fourth is a choice of this project | [J Biomech 1994;27:1077](https://doi.org/10.1016/0021-9290(94)90224-0) |
| strength of women | their joints turn 0.40 to 0.47 as hard as those of men half as heavy again at shoulder, elbow and wrist, 0.51 to 0.57 at the trunk and 0.63 to 0.87 at hip, knee and ankle. This project takes 0.5, 0.6 and 0.72 for a body of 60 beside one of 72 kg | [J Biomech 2007;40:2442](https://doi.org/10.1016/j.jbiomech.2006.11.013), [Spine 1990;15:289](https://doi.org/10.1097/00007632-199004000-00008), [J Biomech 2007;40:3105](https://doi.org/10.1016/j.jbiomech.2007.03.022) |
| `strength` | after four years of training men had 1.60 times the torque of untrained ones at the knee and 1.41 times the section of muscle; students of sport turned one arm back with 106 Nm and up with 83, 1.15 and 1.32 times those above. Somebody who trains lies at 1.25 | [J Appl Physiol 2020;128:1000](https://doi.org/10.1152/japplphysiol.00224.2019), [Biomechanics 2025;5:49](https://doi.org/10.3390/biomechanics5030049) |
| `collarbone` | in five specimens the capsule of its inner joint kept its outer end from sinking with 44 to 89 N. That it holds as much against rising is a choice of this project | [J Anat 1967;101:159](https://pmc.ncbi.nlm.nih.gov/articles/PMC1270866/) |
| `socket` | the head of the humerus slipped over the rim under a push across of 0.60 of the one into the socket downwards and 0.32 forwards, and of 0.53 upwards without the labrum, which adds a tenth, in ten shoulders; of 0.60 at most in another ten. The pressure of the air held the joint with 146 N on average in 18. The way backwards is a choice of this project, near that forwards; where the socket looks is measured on the model's own blade | [J Bone Joint Surg Am 2001;83:1062](https://doi.org/10.2106/00004623-200107000-00013), [J Shoulder Elbow Surg 1993;2:27](https://doi.org/10.1016/S1058-2746(09)80134-1), [Arthroscopy 1992;8:166](https://doi.org/10.1016/0749-8063(92)90031-6) |

What the tests hold the result to:

| What | Measured | Source |
|---|---|---|
| a hang with bent elbows | the muscles that bend the fingers worked alike in 17 climbers with straight arms and with the elbows at 135 and 90 | [Front Sports Act Living 2023;5:1251089](https://doi.org/10.3389/fspor.2023.1251089) |
| the hands of a push-up | held still by 28 men, they carry 69 % of the body at the top and 75 at the bottom | [J Strength Cond Res 2011;25:497](https://doi.org/10.1519/JSC.0b013e3181bde2cf) |
| 10 kg in a relaxed arm beside the body | they press the shoulder with 12 % of the body's weight, 9 to 18, in four people with an instrumented joint | [J Biomech 2009;42:1840](https://doi.org/10.1016/j.jbiomech.2009.05.035) |
| 1.5 kg lifted with a straight arm | they press the shoulder with 105 % of the body's weight, 90 to 125, in the same four people | the same |
| 30 kg in one hand | they press the lower back 1.8 times as hard as 15 kg in each hand, not measured but worked out from the activity of the muscles of six people who walked. The test allows a quarter to either side | [Ergonomics 2013;56:293](https://doi.org/10.1080/00140139.2012.752528) |

## The limits of the joints

What the ranges and rules of `rig/limits.yaml` go by, in degrees unless it says otherwise.

### The ranges

Counted between the bones, as a goniometer reads them. An outer end lies where 97 to 98 of 100 people have stopped, or at the mean and twice the spread. Where people who train for it go further on average, it lies there. An easy end is the mean of people who do not train for it. A single number in the table is a mean, the one in brackets is what 97.5 of 100 people do not pass.

| Range | Men | Women | Source |
|---|---|---|---|
| elbow bent, and beyond straight | 145 (158), 1 (10) | 150 (160), 5 (14) | [CDC](https://archive.cdc.gov/www_cdc_gov/ncbddd/jointrom/index.html) |
| palm turned down, and up | 77 (90), 85 (102) | 82 (92), 91 (112) | CDC |
| wrist back, and bent | by itself 66 to 70, 70 to 73; pressed 79 ± 10, 87 ± 9 | 74 to 76, 80; 84 ± 8, 90 ± 13 | [J Hand Microsurg 2019;11:88](https://doi.org/10.1055/s-0038-1676134), [J Physiol Anthropol 2016;35:23](https://doi.org/10.1186/s40101-016-0112-8) |
| wrist to the thumb, and to the little finger | 23 to 24, 33 to 37; 95 of 100 stop at 37, 48 | 23 to 26, 37 to 38; 36, 43 | the same, [NASA-STD-3000](https://standards.nasa.gov/system/files/tmp/MSIS%20NASA-STD-3000-V1_0.pdf), figure 3.3.2.3.1-1 |
| fingers at the knuckles, bent and back | 80 to 84 ± 10, 22 to 31 ± 8 to 15, both sexes | the same | [Hand 2019;14:259](https://doi.org/10.1177/1558944717736823) |
| fingers in the middle, and at the tip, from end to end | 101 to 109 ± 6, 84 to 95 ± 12, both sexes | the same | [J Orthop Surg Res 2019;14:173](https://doi.org/10.1186/s13018-019-1177-y) |
| thumb at its base, and at the tip, bent and back | 60 (43 to 70) and 8, 88 (80 to 90) and 12, both sexes | the same | [Hand 2013;8:179](https://doi.org/10.1007/s11552-013-9492-y) |
| arm forwards | 169 (181) | 172 (181) | CDC |
| arm behind the body | 66 ± 5; in a dip 88 ± 9 | 68 ± 7 | J Physiol Anthropol 2016, [Int J Environ Res Public Health 2022;19:13211](https://doi.org/10.3390/ijerph192013211), swimmers below |
| thigh raised | 130 (143) | 134 (148) | CDC |
| thigh turned in, and out | 37 ± 7, 47 ± 8 | 48 ± 9, 41 ± 8; dancers of both sexes 61 ± 6 out | J Physiol Anthropol 2016, [BMC Musculoskelet Disord 2025;26:444](https://doi.org/10.1186/s12891-025-08692-y) |
| knee bent | 138 (151); kneeling on it 161 ± 3 | 142 (154) | CDC, [J Orthop Surg Res 2022;17:192](https://doi.org/10.1186/s13018-022-03080-x) |
| foot down | 55 (71) | 62 (79) | CDC |
| sole turned in, and out | 21 ± 6, 14 ± 5 | 25 ± 6, 17 ± 5 | [J Athl Train 2011;46:126](https://doi.org/10.4085/1062-6050-46.2.126) |
| toes up, the big one against its bone in the foot | 73 ± 16, both sexes | the same | [J Foot Ankle Res 2015;8:63](https://doi.org/10.1186/s13047-015-0122-5) |
| neck forwards, back, to a side, turned | 65 ± 12, 61 ± 9, 43 to 45 ± 12, 71 to 75 ± 8, both sexes; 95 of 100 stop at 71, 103, 64, 100 | 84, 103, 63 to 77, 109 | [Chiropr Man Therap 2019;27:9](https://doi.org/10.1186/s12998-018-0223-x), NASA-STD-3000 |
| lower back forwards, and back | 54 ± 9, 26 ± 9 | 53 ± 9, 35 ± 11 | [PLoS One 2014;9:e116186](https://doi.org/10.1371/journal.pone.0116186) |
| chest forwards, and back | 12 ± 4, 11 ± 4 | 12 ± 4, 8 ± 4 | [J Orthop Sports Phys Ther 2011;41:266](https://doi.org/10.2519/jospt.2011.3456) |
| trunk to a side, and turned | 25 ± 4, 52 ± 9 | 21 ± 4, 44 ± 11 | J Physiol Anthropol 2016 |

- **From the CDC** come single measurements of 114 men and 143 women aged 20 to 44, moved by an examiner. The percentiles were worked out from them here, from the mean of both sides of each person.
- **Where the bones stop it earlier:** in the deepest bend the front tip of the ulna meets the upper arm bone, so the elbow ends at 150 and 154. The bones of the knee touch when it stands straight, so it goes 2 beyond straight, although people go further.
- **Trunk to a side:** measured on the line to the lowest vertebra of the neck, as in the study, the joints at their ends give 28 in both bodies.
- **Arm behind the body:** nobody was found who was measured further than in a dip or as a swimmer. The end is their mean and once the spread.
- **Palm down** ends 2 short of what was measured. There the forearm would stand half a turn from rest, and the way back would no longer be clear.
- **Choices of this project:** the ranges of the pelvis, which tips the whole trunk, of the collarbone and the shoulder blade at will, of the thumb's saddle joint and of the toes downwards; that the middle and the end of a finger stop when straight; the outer ends of neck and trunk, which lie within what was measured, and their easy ends at about two thirds of the way.

### The rules

| Rule | Measured | Source |
|---|---|---|
| `hamstrings` | a straight leg raised to 88 ± 9 untrained, 130 to 155 by dancers, 122 to 182 by gymnasts, all with the pelvis' tilt in it; 98 ± 19 with the pelvis held | [PeerJ 2020;8:e9237](https://doi.org/10.7717/peerj.9237), [J Sports Sci Med 2014;13:105](https://pmc.ncbi.nlm.nih.gov/articles/PMC3918545/), [Phys Sportsmed 2024;52:200](https://doi.org/10.1080/00913847.2023.2215775) |
| `rectus_femoris` | lying on the front the knee bends to 134 (100 to 158); a knee bent 80 costs 9 of the hip's way back | [Int J Sports Phys Ther 2023;18:368](https://doi.org/10.26603/001c.73190), [J Orthop Sports Phys Ther 2000;30:307](https://doi.org/10.2519/jospt.2000.30.6.307), the slope [J Biomech 2007;40:2628](https://doi.org/10.1016/j.jbiomech.2006.12.017) |
| `hip_extension` | straight back 9 ± 5, nobody past 35; the back leg of dancers in a split 31 ± 7 and 43 ± 13, opened 26 to 30 and turned out 27 | [Acta Orthop Scand 1982;53:205](https://doi.org/10.3109/17453678208992202), [Am J Sports Med 2011;39:557](https://doi.org/10.1177/0363546510386002) |
| `hip_abduction` | 39 ± 7 (15 to 55); dancers' side split 72 with the hip bent 62 to 73 | the same two |
| `hip_adduction`, `hip_rotation` | the capsule alone, by the hip's bend: drawn in 4 at −12, 32 at 60, 11 at 112; inward 36 at 30, 10 at 112; outward 15 at −12, 48 at 112 | [J Biomech 2015;48:3803](https://doi.org/10.1016/j.jbiomech.2015.09.002) |
| `knee_rotation` | 23 out and 10 in with the knee bent 5; 45 and 25 from 30 to 90; outwards beyond 140 as far as the bones of the model let it, a choice of this project | [Am J Sports Med 1983;11:152](https://doi.org/10.1177/036354658301100308) |
| `calf` | 4 ± 8 with a straight knee, 21 ± 9 from a bend of 20 on; under the body's weight 25 ± 7 and 39 ± 7 | [BMC Musculoskelet Disord 2014;15:246](https://doi.org/10.1186/1471-2474-15-246) |
| `belly` | the model's own: a thigh lies 17 mm in the belly at 130, 31 at 140, 44 at 150 | "limits hold" |
| `arm_lift` | straight behind 61 ± 14, swimmers 91 ± 10; back from the side 40 ± 6, across the chest 154 ± 7 | [NASA RP-1024](https://ntrs.nasa.gov/citations/19790003563), [Front Psychol 2019;10:478](https://doi.org/10.3389/fpsyg.2019.00478) |
| `arm_turn` | out to the side 90 ± 22 in and 118 ± 21 out, in front 49 ± 19 and 120 ± 12, swimmers 132 ± 12 out; overhead the head of the humerus is held | [J Shoulder Elbow Surg 2005;14:602](https://doi.org/10.1016/j.jse.2005.05.003), [Surg Radiol Anat 2014;36:755](https://doi.org/10.1007/s00276-014-1257-y) |
| `triceps` | the arm goes up 191 with a straight elbow and 143 with a bent one | NASA RP-1024 |
| `blade_up`, `blade_shrug`, `blade_forward` | the blade turns up 39 from hanging to overhead; from hanging to 150 the shoulder's lowest place goes from 14 below to 27 above, its foremost from 30 to 3 | [J Bone Joint Surg Am 2009;91:378](https://doi.org/10.2106/JBJS.G.01483), [J Biomech 2007;40:86](https://doi.org/10.1016/j.jbiomech.2005.11.010) |
| `shoulder_shrug` | with the arm hanging the collarbone can be pushed up 25 ± 5 and the shoulder lowered by 14; the blade that glides up takes from the same way | [JSES Int 2023;7:147](https://doi.org/10.1016/j.jseint.2022.09.014), [J Biomech 2007;40:86](https://doi.org/10.1016/j.jbiomech.2005.11.010) |
| `wrist`, `fist`, `fingers_back` | each bend is widest near the middle of the other; a fist takes 27 % of the wrist's flexion; a wrist 80 back takes 6 to 18 of the fingers' way back | [Clin Biomech 2005;20:177](https://doi.org/10.1016/j.clinbiomech.2004.10.002), [J Hand Surg Am 2008;33:1287](https://doi.org/10.1016/j.jhsa.2008.04.034), [Hand 2019;14:259](https://doi.org/10.1177/1558944717736823) |
| `spine_turn`, `neck_turn` | a joint bent to its end turns less; with the chin on the chest 44 of the neck's 84 are left, most of them at the skull | [Man Ther 2008;13:300](https://doi.org/10.1016/j.math.2007.01.016), [2004;9:197](https://doi.org/10.1016/j.math.2004.04.004) and [2011;16:167](https://doi.org/10.1016/j.math.2010.10.002) |

- **Spine and neck:** a lumbar spine turns 4 to 5 to a side in all, 11 at most (Acta Orthop Scand Suppl 212, 1985; 1.2 to 1.7 a level, [Eur Spine J 2007;16:1867](https://doi.org/10.1007/s00586-007-0373-3)), and the chest 25 ± 5 ([Spine 2012;37:E1318](https://doi.org/10.1097/BRS.0b013e318267254b)). Of a neck's 70, 38 lie between the skull and the second vertebra ([Spine 2004;29:2826](https://doi.org/10.1097/01.brs.0000147806.31675.6b)).
- **Arm behind the body:** passive 73 ± 12 beside the 61 ± 14 and 91 ± 10 above, all with the blade held apart. No measurement of a hang behind the body was found, and none by direction for an arm raised behind the plane of the shoulders.
- **A relaxed hang:** no measurement was found. How far it draws the shoulders up is derived from how far a hanging arm's shoulder can be pushed up (25 ± 5), from the 12 that are left of it with the arm overhead (J Biomech 2007, as above) and from photographs.

## How the shoulder moves with the arm

What the `shoulder_rhythm` of `rig/joints.yaml` and `tests/test_strung.py` go by, in degrees, against the trunk with the arm raised to about 145. The two axes are fitted to these and to the chest of both bodies, so that the blade neither lies in a rib nor stands far off one while the arm rises.

| Where | Measured | Source |
|---|---|---|
| blade | by bone pins: turned up 49, tipped back 10, turned in 33 to 43 | [J Shoulder Elbow Surg 2009;18:960](https://doi.org/10.1016/j.jse.2009.02.001) |
| blade | from rest, in eight people: tipped back by 30, turned out by 24 | [J Shoulder Elbow Surg 2001;10:269](https://doi.org/10.1067/mse.2001.112954) |
| arm | on the chest it reaches 148 ± 24 to the front and 156 ± 11 to the side; the spine gives the rest | [BMC Musculoskelet Disord 2024;25:993](https://doi.org/10.1186/s12891-024-08093-7) |
| collarbone | drawn back 35 to 44, up 12 to 23 | [J Bone Joint Surg Am 2009;91:378](https://doi.org/10.2106/JBJS.G.01483), [Clin Biomech 2005;20:700](https://doi.org/10.1016/j.clinbiomech.2005.03.008) |

## How the knee bends

What the joints `shin` and `kneecap` in `rig/joints.yaml` go by.

| What | Measured | Source |
|---|---|---|
| the thigh bone on the shin | up to 120 degrees its outer end rolled back by 15 to 22 mm and its inner end hardly moved, in five living knees and in ten; beyond that both went back by another 9 to 10 | [J Bone Joint Surg Br 2004;86:925](https://doi.org/10.1302/0301-620X.86B6.14589), [J Biomech 2005;38:269](https://doi.org/10.1016/j.jbiomech.2004.02.008) |
| the cartilage between them | both layers together 3.6 mm thick on the inner side and 4.4 on the outer in 57 men, 2.9 and 3.6 in 40 women | [Osteoarthritis Cartilage 2007;15:666](https://doi.org/10.1016/j.joca.2006.12.003) |
| the kneecap's share of the bend | it turned 65 % as far as the knee bent in 97 healthy people, and 0.66 times as far, evenly up to a bend of 165, in nine | [Knee 2023;41:9](https://doi.org/10.1016/j.knee.2022.12.011), [Int Orthop 2013](https://doi.org/10.1007/s00264-013-1958-6) |

One axis cannot roll both ends as measured. The axis of the knee stands where the two bones stay 3 mm apart, about the thickness of the cartilage, as evenly as they can from 20 to 150 degrees. That is worked out on the bones of each body. The place of the kneecap's axis is a choice of this project: there it stays near the thigh bone, its tip, which rests on the shin bone when the knee is straight, hardly sinks into it, and the tendon below it keeps its length best over the whole bend, on both bodies. That it takes its share of a turn of the shin about its own bone as well is another.

## The weight of the body's parts

What `rig/balance.yaml` and the `balance` of `rig/bodies/female.yaml` go by: measured means.

| What | Measured | Source |
|---|---|---|
| mass and centre of each part | in percent of the body's mass and of the part's length, for men and for women; the three parts of the trunk, from the shoulders down, are 170.7, 215.5 and 145.7 mm long in men and 142.5, 205.3 and 181.5 in women | [J Biomech 1996;29:1223](https://doi.org/10.1016/0021-9290(95)00178-6), tables 4 and 5, after Zatsiorsky and Seluyanov |

## The muscles of head and foot, the eyes and the lids

What `catalog/sheets.yaml` goes by, in mm unless it says otherwise. Where a study has men and women apart, his are taken. No thickness was found for the risorius, the nasalis, the muscles of the ear and the occipitalis.

| Where | Measured | Source |
|---|---|---|
| size of the head | it hardly follows stature: heads of men of 1.72 m are 0.2 to 0.7 % smaller than of men of 1.76 m | ANSUR II, as below |
| order of the layers | origins and insertions of the muscles of the face, a review | [Swiss Dent J 2018;128:678](https://doi.org/10.61872/sdj-2018-09-442) |
| frontalis | its bellies part 47 over the notch above the eye; length and width; its outer border 11 past the temporal line | [Ophthalmic Plast Reconstr Surg 2015;31:66](https://doi.org/10.1097/iop.0000000000000244), [Aesthetic Plast Surg 2021;45:164](https://doi.org/10.1007/s00266-020-01937-2), [Plast Reconstr Surg 2019;143:293e](https://doi.org/10.1097/prs.0000000000005202) |
| frontalis, procerus, corrugator, orbicularis oculi | thickness by ultrasound of 127 adults: frontalis 1.04; orbicularis oculi 1.07 in the upper lid and 1.19 at the rim, 1.5 and 1.65 below | [Toxins 2025;17:595](https://pmc.ncbi.nlm.nih.gov/articles/PMC12737698/) |
| orbicularis oculi | it reaches 14 above, 12 below and 25 beside the rim of the orbit | [Ophthalmic Plast Reconstr Surg 2014;30:198](https://doi.org/10.1097/iop.0000000000000027) |
| corrugator; procerus | size of the one, width of the other | [Aesthetic Plast Surg 2026;50:5530](https://pmc.ncbi.nlm.nih.gov/articles/PMC13433588/); [Toxins 2019;11:560](https://pmc.ncbi.nlm.nih.gov/articles/PMC6832436/) |
| occipitalis | 61 by 32, 30 off the midline | [Surg Radiol Anat 2015;37:1087](https://doi.org/10.1007/s00276-015-1458-z) |
| muscles of the ear | size and place | [Aesthetic Plast Surg 2021;45:309](https://doi.org/10.1007/s00266-020-02045-x), [World Neurosurg 2024;186:e721](https://doi.org/10.1016/j.wneu.2024.04.040) |
| levator labii superioris | size | [Rev Assoc Med Bras 1997;43:185](https://doi.org/10.1590/s0104-42301997000300003), [Aesthet Surg J 2018;38:463](https://pmc.ncbi.nlm.nih.gov/articles/PMC5888959/) |
| zygomaticus major and minor | size and place, on 150 and 40 halves of a face | [Biomedicines 2026;14:1906](https://pmc.ncbi.nlm.nih.gov/articles/PMC13604665/), [Clin Anat 2026;39:662](https://pmc.ncbi.nlm.nih.gov/articles/PMC13472269/) |
| muscles that raise the lip | their lines of pull | [Ann Plast Surg 2018;81:203](https://doi.org/10.1097/sap.0000000000001507) |
| depressor anguli oris, depressor labii inferioris | size and place | [Surg Radiol Anat 2008;30:403](https://doi.org/10.1007/s00276-008-0343-4), [J Craniofac Surg 2021;32:2230](https://doi.org/10.1097/scs.0000000000007622), [J Plast Reconstr Aesthet Surg 2024;88:296](https://doi.org/10.1016/j.bjps.2023.11.008), [Plast Reconstr Surg 2014;134:917](https://doi.org/10.1097/prs.0000000000000589), [Cosmetics 2019;6:65](https://doi.org/10.3390/cosmetics6040065) |
| mentalis | size and place | [Toxins 2021;13:96](https://pmc.ncbi.nlm.nih.gov/articles/PMC7911364/) |
| orbicularis oris | 3.7 to 5.0 thick, its deep layer 1.6 | [Int J Clin Exp Med 2015;8:3391](https://pmc.ncbi.nlm.nih.gov/articles/PMC4443063/) |
| modiolus | 15.8 beside and 1.5 under the corner of the mouth, in 53 people in their twenties | [Plast Reconstr Surg 2026;158:938e](https://doi.org/10.1097/prs.0000000000012745) |
| chewing muscles | volume and sections by MRI of 22 adults; in seven men of 1.80 m the masseter has 34 cm³, the temporalis 63, the medial pterygoid 13, the lateral 10 | [Front Bioeng Biotechnol 2026;14:1888163](https://pmc.ncbi.nlm.nih.gov/articles/PMC13617056/) |
| temporalis; masseter | size of the one; thickness of the other at rest | [Biomed Res Int 2026;2026:3179553](https://pmc.ncbi.nlm.nih.gov/articles/PMC12856366/); [Acta Acad Med Sin 2001;23:60](https://pubmed.ncbi.nlm.nih.gov/12905821/) |
| eye | the globe by CT of 250 people; width of the cornea; its front 18.8 ± 2.8 before the outer rim of the orbit | [J Ophthalmol 2014;2014:503645](https://pmc.ncbi.nlm.nih.gov/articles/PMC4238270/), [PeerJ 2025;13:e19227](https://pmc.ncbi.nlm.nih.gov/articles/PMC11970417/), [Can J Ophthalmol 2023;58:461](https://doi.org/10.1016/j.jcjo.2022.05.004) |
| opening of the lids | 28.6 ± 1.8 long in men, 27.7 in women; the margins 3.7 ± 0.8 over and 5.6 ± 0.8 under the middle of the pupil; the corners 36 and 39 degrees | [Biol Sex Differ 2016;7:23](https://pmc.ncbi.nlm.nih.gov/articles/PMC4841054/), [Int Ophthalmol 2023;43:2695](https://pmc.ncbi.nlm.nih.gov/articles/PMC10371930/), [Quant Imaging Med Surg 2025;15:882](https://pmc.ncbi.nlm.nih.gov/articles/PMC11744102/) |
| plates of the lids | height towards the nose, in the middle and beside: 6.2, 9.3 and 7.1 above, 3.9, 4.6 and 3.8 below | [J Craniofac Surg 2016;27:496](https://doi.org/10.1097/scs.0000000000002369) |
| sole of the foot | the plantar aponeurosis and its five slips, on 8 feet | [PLoS One 2014;9:e84347](https://pmc.ncbi.nlm.nih.gov/articles/PMC3879302/) |

## The female body

What `rig/bodies/female.yaml` goes by: how a measure of women stands to that of men.
| Where | Measured, women to men | Source |
|---|---|---|
| proportions | stature 1629 against 1761 mm. Beside that, at the same stature: height of the ankle 0.945, of the tenth rib 1.017; length of the foot 0.981; breadth of the shoulders 0.959, of the pelvis at its crests 1.067; girth of the neck 0.920 | [ANSUR II](https://www.openlab.psu.edu/datasets/ansur2/), the survey of the US Army of 2012 (Gordon and others, NATICK/TR-15/007), cleared for unlimited public release: the 586 women and 688 men of 20 to 30 with a body mass index of 18.5 to 24.9 |
| chest | the rib cage 10 to 12 % smaller in section at the same height | [Am J Respir Crit Care Med 2003;168:305](https://doi.org/10.1164/rccm.200208-876oc) |
| pelvis | by CT, in mm: the inlet 6 % wider, the ischial spines 19 % further apart, the outlet 17 to 25 % wider, the arch under the symphysis 34 degrees more open, the height from the front of the crest to the sit bone 9 % less | [Int J Legal Med 2024;138:1381](https://pmc.ncbi.nlm.nih.gov/articles/PMC11164820/), [Sci Rep 2025;15:33800](https://pmc.ncbi.nlm.nih.gov/articles/PMC12484652/) |
| bones | head of the femur 42 to 43 against 48 mm; size of the vertebral bodies | [J Forensic Sci 2012;57:35](https://doi.org/10.1111/j.1556-4029.2011.01953.x); [Int J Spine Surg 2020;14:175](https://doi.org/10.14444/7028), [Sci Rep 2025;15:20756](https://pmc.ncbi.nlm.nih.gov/articles/PMC12218285/) |
| face | breadth between the angles of the jaw 0.929, of the forehead 0.941, of the nose 0.899, of the mouth 0.948, between the eyes 0.947; height from the root of the nose to the mouth 0.954, to the chin 0.935, skin of the upper lip 0.893, under the lower 0.877, red of the lips 0.99; depth from the ear to the root of the nose 0.939, under it 0.935, to the chin 0.919 | [Biol Sex Differ 2016;7:23](https://pmc.ncbi.nlm.nih.gov/articles/PMC4841054/) |
| cheekbones, ears | breadth of the cheekbones 0.950; how far the ears stand out 0.892 | ANSUR II |
| brow, chin | the brow stands out 6.3 against 7.6 mm over the nose; the chin is pointed in 82 % of women, square or round in 79 % of men | [Cureus 2026;18:e111376](https://pmc.ncbi.nlm.nih.gov/articles/PMC13395399/), [Medicina 2026;62:398](https://pmc.ncbi.nlm.nih.gov/articles/PMC12943783/) |
| volume of the muscles | 0.60 above the hips, 0.67 below; of all their muscle women have a smaller share in the chest, a little smaller in deltoid and triceps, larger in the glutes | [J Appl Physiol 2000;89:81](https://doi.org/10.1152/jappl.2000.89.1.81), [J Appl Physiol 2026;140:1](https://doi.org/10.1152/japplphysiol.00772.2025) |
| volume of single muscles | quadriceps 0.64, psoas 0.59 and iliacus 0.65, for which this project chose 0.64 and 0.77; in sprinters hamstrings and adductors 0.72, calf 0.83, gluteus medius 0.77; extensors of the forearm 0.59; masseter 0.70, temporalis 0.74, medial pterygoid 0.61, lateral 0.67 | [J Appl Physiol 2026;140:1](https://doi.org/10.1152/japplphysiol.00772.2025); [J Appl Physiol 2024;136:1568](https://doi.org/10.1152/japplphysiol.00009.2023); [BMC Med Imaging 2008;8:6](https://doi.org/10.1186/1471-2342-8-6); [Front Bioeng Biotechnol 2026;14:1888163](https://pmc.ncbi.nlm.nih.gov/articles/PMC13617056/) |

## What the viewer goes by

Two pieces of code follow that of others, who give it away: the grid of the floor, under the [Unlicense or CC0](https://gist.github.com/bgolus/3a561077c86b5bfead0d6cc521097bae), and the distance of two colours by Björn Ottosson, in the [public domain](https://bottosson.github.io/posts/oklab/).

| What | Goes by | Source |
|---|---|---|
| grid of the floor | a line is never drawn thinner than a pixel but fainter, and crowded lines settle into their average | Ben Golus, [The Best Darn Grid Shader (Yet)](https://bgolus.medium.com/the-best-darn-grid-shader-yet-727f9278b9d8) |
| shade in the hollows | each pixel looks round itself for what stands out in front of its surface | McGuire, Mara and Luebke, [Scalable Ambient Obscurance](https://diglib.eg.org/handle/10.2312/EGGH.HPG12.097-103), 2012 |
| noise | a formula that gives each pixel a value of its own, so that soft gradients show no bands | J. Jimenez, [Next Generation Post Processing in Call of Duty: Advanced Warfare](https://www.iryoku.com/next-generation-post-processing-in-call-of-duty-advanced-warfare/), SIGGRAPH 2014 |
| colour vision | what people without red or green cones see | [IEEE Trans Vis Comput Graph 2009;15:1291](https://doi.org/10.1109/tvcg.2009.113) |
| from one pose to the next | the new pose counts at once and the rest of the way fades, along the course of a person's own reach | D. Bollo, [Inertialization](https://www.youtube.com/watch?v=BYyv4KTegJI), GDC 2018; [J Neurosci 1985;5:1688](https://doi.org/10.1523/jneurosci.05-07-01688.1985) |
| when a wait shows a bar | up to a second a wait keeps the flow of thought; past it, it needs feedback | [Miller 1968](https://doi.org/10.1145/1476589.1476628), [Card, Robertson and Mackinlay 1991](https://doi.org/10.1145/108844.108874), Nielsen 1993 |
| how the bar fills | one that gets faster towards the end is judged shorter; ribs that run back against it make it feel about 11 % shorter | [Harrison and others 2007](https://doi.org/10.1145/1294211.1294231), [Harrison, Yeo and Hudson 2010](https://doi.org/10.1145/1753326.1753556) |
