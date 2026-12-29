# How the muscles of the limbs are worked out

Muscles and tendons as volumes that come to rest between the moving bones, worked out before a release (`pipeline/tissue/`, `rig/tissue.yaml`). An app gets skin weights and a few local shapes from it and computes nothing. The decision is [ADR 62](adr/62-muscles-from-solved-volumes.md), what an app does with the shapes stands in [the guide](integration/shapes.md). This is the working description of the branch `feature/muscle-mechanics`; who does what on it: [muscle-mechanics-split.md](muscle-mechanics-split.md).

## Why

Skinning keeps no volume and knows no neighbour. Today's right side, in the poses below:

| Pose | Least volume of a muscle, of that at rest | Edges through a neighbour's face | Deepest point in a neighbour |
|---|---|---|---|
| at rest, arm | 1 | 3,630 | 4.0 mm |
| elbow 150 | pronator teres 0.46, brachioradialis 0.58, brachialis 0.76 | 6,585 | 13.3 mm |
| at rest, leg | 1 | 3,458 | 3.3 mm |
| knee 160 | biceps femoris, short head 0.81, popliteus 0.84 | 6,392 | 21.1 mm |

## How

- **Cages** (`cage.py`): the cubes of one lattice round each muscle, cut into tetrahedra of one shape, so none is flat; each counts with the tissue that fills it. The visible points ride in them with shares that are never negative. Parts that a cube holds without joining them get nodes of their own.
- **One start without overlap** (`apart.py`, `rest.py`): the muscles are meshed 0.3 mm too wide and simplified to faces of some 9 mm, which cut through each other at rest. Those of all regions are moved apart together, as an app shows one surface at rest and a muscle may lie in two regions: 21,389 crossings become 2,879, by 0.45 mm in the mean. What does not come apart is left out of the contact there and named (`Region.unclear`).
- **What lies beside** (`anatomy.beside`): the muscles next to a region that none of its turns bends or draws out go with the bone they lie along, as walls. Without them the region's muscles spread to where these are: with the knee at 160 degrees the hamstrings lay 14 mm deep in vastus lateralis, with the arm raised the pectoralis 5 mm in the wall of the belly. At rest they move out of the region's muscles by themselves, by 4 mm at most; where one still cuts through a muscle, 2 mm deep at most, contact is left out as above. A wall is open where a joint turns, and round a bone that moves against it and what is fixed to that, 12 mm wide at elbow and knee (`opens`): with the knee at 140 degrees the head of the fibula pressed the tendon of the biceps femoris against vastus lateralis, which does not give way as a wall, and drew it 11 mm off the bone. The quadriceps is a wall at the knee, which bends it: there it goes as its skin weights carry it.
- **Ends** (`anatomy.py`): the bones a muscle is fixed to are chosen among those it lies on in the model. Its points there are bound to the bone by a stiff bond over their area. Fixing whole tetrahedra instead tied some to both bones of the elbow, and the bend stopped at 7. A point counts as fixed only where its distance from the other end stays between 0.5 and 1.6 of that at rest over the region's poses: a muscle that lies on its bone down to the joint slides there. Nor where a second bone comes nearer than 3 mm to it in any pose: a point of pronator teres on the humerus lay 13 mm below the joint, where the ulna swings to. Where a bone closes on nearly all of an end, the three points stay that it covers least. The tibia runs over the whole origin of plantaris, 11 mm deep: with none of it fixed the muscle slid 11 cm off the femur, with all of it it was drawn into the tibia from 80 degrees on. How far above the elbow the origins of brachialis, brachioradialis and the long extensor of the wrist stop is taken from Gray's Anatomy (`short`), as here they lie on the bone down to the joint. The muscles that come from one tendon at the elbow, flexors and extensors, are joined where they lie on each other within 6 cm of its middle (`grown`), and so are the heads of the triceps, which end in one: that they are is known of any body, how far is judgement. By itself the medial head reaches the ulna only with flesh that the joint squeezes, and was drawn out to a thread through the humerus. The rim of an end is bound a hundred times softer than its core. Where a thin tendon was lost on the lattice (long head of the biceps, coracobrachialis) a strand bridges the 5 to 6 mm.
- **Fibres** (`fibres.py`): the harmonic field between the two ends. Derived, not measured; unclear places pull and shorten nothing. Those of a tendon begin at its far end alone: soleus is joined to the calcaneal tendon all along, a field from there left it without fibres, and it stretched by 14 % while the calf slid up the leg.
- **Material** (`law.py`, `cells.py`): the reduced law of the specification with active shortening that keeps volume. The volume is held as the mean of each cube, with one pressure eliminated, as single linear tetrahedra lock: where each held its own at 0.4 of the cube's stiffness, a bar two to four cubes thick was 40 to 15 times too stiff to bend. Now each may give or take 4 %, and is held hard only beyond, over the next 8 % more and more: where that came in at once, over 2 %, steps shot past it in one to twenty cubes and were cut to a tenth for all of them. The bar is 2.1 to 1.3 times too stiff. One that is pressed to less than a quarter of its volume resists that without end. One more pressure for each whole muscle holds what its visible surface encloses, which lost up to 3 % though every cube kept its own: the flat faces cut across them. The pull of a muscle's fibre begins softly over the first 2 % of its stretch. A tendon has all its stiffness from its length at rest on and goes slack over the 0.4 % below it, as with a soft beginning too it would give its first 2 % to the least pull.
- **Fascia** (`sheet.py`, `wrap.py`): a shell with thickness that resists stretch and bending. The figure has no deep fascia of arm and thigh, and a muscle that shortened stood off the bone, or slid out over its neighbour; with the hip at 90 degrees rectus femoris bowed off the other three heads. A sleeve lies taut round the muscles of a segment, held to the bone at its rims, or along its edge as that of the forearm is to the back of the ulna. It is assumed and never shown. None comes near the elbow, which the muscles in front of it span as it bends: with sleeves down to it, origins down to the joint and half the tone the biceps passed 25 mm from the axis at 90 degrees, where 47 ± 4 were measured on ten arms ([Murray 2002](https://doi.org/10.1016/s0021-9290(01)00173-7)); now 39. Flesh that is squeezed out of a closing joint has a layer round it as firm as a sleeve, against creases alone (`sheet.Epimysium`): without it it came out in folds, each time others.
- **Parts of one muscle** (`grown`): the figure shows deltoid, pectoralis major and trapezius in three parts each. They are grown together wherever they lie on each other: as bodies of their own the parts of the deltoid stood open over the joint with the arm drawn back.
- **Load:** passive, the declared reference load, or beside it an activation of the pilot's muscles from 0 to 1, by which they shorten to 0.8 of their length at most (a technical choice). The reference load: every fibre between bones that are turned against each other is by itself 3 % shorter than it is in the tissue (6 in the arm), more where the muscle is thinner than in the mean of its free part so that the same force goes on along it, never longer than at rest, evened out along the fibres (`fibres.Even`) and coming in over the first 30 degrees. In a muscle that comes from several bones each fibre wakes by its own (`fibres.shares`): soleus sleeps as the knee bends, though plantaris, which is part of it here, comes from the femur. So a muscle whose ends come together stays taut, pulls a little and always as much; it says nothing of force. The rig's paths ([ADR 11](adr/11-roles-and-stretch.md)) told the shortening before, and hardly any for brachialis, brachioradialis and the short head of the biceps, which hung slack in the bend.
- **Contact** (`touch.py`): the logarithmic barrier between points and faces and between edges, on the visible surface itself, without friction. A step goes no further than nothing meets anywhere on its way, the bow of a turning bone included, and no tetrahedron loses more than 0.8 of its volume. Where two bones that move against each other close, their faces are left out of it: those that face the other one within 2 mm and those that lie inside it.
- **Closing joints** (`Region.shut`, `expel.py`): the rig turns a joint about one axis, and in a deep bend its bones lie in each other, by up to 7 mm at the elbow and 15 at the knee. No flesh has room there, and the source has some: the lattice gave to the muscles what in a body is cartilage, capsule and fat. Flesh at whose place two bones leave each other less than 2 mm in one of the poses has 2 % of a muscle's stiffness and none against straying, so that it lets itself be squeezed out; the limit for single elements is not asked of it. Only the faces that close are out of the contact, cut to 3 mm for that. With all within 4 mm left out the calf slid over the rim of the tibia into it, 17 mm at 160 degrees; with none inside another bone left out the knee at 120 took seven times the energy, and flesh was crushed to nothing. On the way a face that closed is asked for again only once 4 mm are between the bones: with one limit for both a tenth of those of the shoulder blade came and went with every degree, and the way ended at 48. The rim of a closed cleft faces nothing and pushes weak flesh along before itself, the lower end of the shoulder blade over the ribs, the shin at the knee: what still bars a step there after a rest goes past the bone it lies on until the pose that was asked for (`System._let_by`). As the bones part, the contact cannot take back what came to lie in one of them: it is drawn out by springs to where the bone is open, lightly on the way, and at the pose harder until it is out. All of it that lies together goes to one side: over a thin rim the nearest way out led half of a face to either, and it stayed caught.
- **No room** (`Region.shut`, `expel.at_joints`): what still passes through a bone within 3 mm of a closed face is counted apart, as `at joints`, and so it is where another bone leaves less than 4 mm, or 8 for flesh that gives. The muscles there are 8 to 10 mm thick at rest, so that none could lie in between with its volume kept: with the arm raised to the side the rig brings the shoulder blade to 2 to 7 mm from the ribs, where a body has two muscles. That is a conflict of the target, told with every pose and hidden by none: the skeleton stays as it is. Two walls that close on each other are flesh that would give, and do so at 4 mm in place of 2.
- **The way** (`solve.py`): each pose is reached from the nearest one reached before. A step moves the bones and the tissue as the stiffness answers; what it would run into is found first and kept apart by pushes that never pull, which made steps three times as long. What the last place left of its forces goes along only where it bars nothing: carried along always, it stopped the elbow for minutes at a time. A step that is barred is taken as far as it goes, and not tried anew at a part of its length. Where that hardly gets on for six steps all comes nearly to rest first, with the bones held: most of what they catch gets out of the way by itself. On the way flesh that gives is held as if its cubes were full (`System._steadied`): a corner of such a cube beside a rim has next to no stiffness by itself, and was foretold to go 20 mm where the bones go a tenth of one.
- **Rest** (`equilibrium.py`, `fronts.py`): damped Newton steps, with as much of the exact stiffness as still has a factor. After the first of them nearly all of the tissue is at rest and a few places go on, where muscles slide on each other or a fold opens: with the elbow at 120 degrees a hundredth of the nodes had four fifths of what a step was worth. So after 6 steps each one of all nodes is followed by steps of the few that go on alone, the others held, and of fewer still (`System._eased`): the same energy under the same bounds, on a matrix of a tenth to a hundredth of the work. Such a part knows all that lies within 8 mm of what moves in it, and ends before anything goes further. A step is told beforehand of the few tetrahedra that it would take far off their volume, as it is of contacts: two to thirty small ones at the rim of a cage had cut it for all. Rest is judged by a step of all nodes alone. The reference load goes along with every step, so that it and the form come to rest together. Rest is where the forces balance and the exact stiffness resists every move, so a muscle does not stay on a ridge it would leave at the least push. A place that is not reached is given back with the reason, never passed off as reached. A contact that is crushed between bones and bars every way may be given up; it is written down with bodies, angle and pressure (`System.given`), and no pose after it counts as passed, but for flesh that has no room in a closing joint: that is counted apart.
- **NumPy is the reference** of every step; `kernels.c` does the same where there is a compiler, on threads of its own and eight elements at a time; what they give does not depend on how many threads there are. The solver is the project's own Cholesky factor in an order of least degree, where SciPy's SuperLU takes seconds. Halving the limb again and again, as before, takes 19.5 GFlop instead of 3.5, as muscles lie beside each other in thin layers.

Only ratios shape the tissue, as nothing but the bones drives it. Forces are therefore no estimate of what a muscle pulls.

| Number (`region.py`, `equilibrium.py`) | Value | Where it is from | What it does |
|---|---|---|---|
| shear stiffness `MU` | 1 kPa | technical choice | scales forces, not shapes |
| passive fibre `FIBRE` | 5 MU | technical choice | how a lengthened muscle shares out its strain |
| tendon `TENDON_MATRIX`, `TENDON_FIBRE` | 5 and 1000 MU | from the length of the calcaneal tendon, which has to hold; far softer than a body's | with 200 it gives 2 to 3 mm more as the foot is drawn up |
| volume `BULK`, `LOOSE` | 900 MU, 0.3 % of it for each tetrahedron | from the bending of a thin bar | a larger share locks |
| straying `FIRM`, `SPARE`, `TOE` | 256 times `BULK` beyond 4 %, coming in over 8 % | from the limit of 8 % for single elements, failed with the elbow at 120 degrees at 12.4 % with 8 times over 2 %, at 9.1 with 32 and at 8.1 with 64 | how far a tetrahedron may go off its volume |
| volume of a whole muscle `WHOLE` | 2 MPa | from the limit of 2 % | keeps it to 0.01 % |
| toe of a fibre `TOE`, `TAUT` | 2 % of a muscle's, 0.4 % of a tendon's | technical choice | a stiffness that comes at once keeps the solver going to and fro |
| contact `CONTACT` | 200 kPa | from a mirror image that has to rest alike within 0.1 mm | with 20 it was 0.3 mm off |
| tone `TONE`, `WAKING` | 3 %, over 30 degrees; 6 % in the arm | technical choice; in the arm from the lever arm of the biceps | how taut a muscle between turned bones is |
| fascia `FASCIA`, `THICK` | 300 MU, 1 mm | technical choice | a sleeve that hardly gives, and against folds in squeezed flesh |
| bond `BOND` | 50 GPa/m | from the 0.2 mm that an end may slip | with two fifths of it the biceps femoris came to 0.31 mm at 140 degrees |
| closing joint `CLEFT`, `SHUT`, `GIVES` | 2 mm, 2 mm, 2 % | technical choice | flesh that has no room, and what is left of its stiffness |
| the same on the way, and where there is no room `WIDER` | 4 mm, 8 mm | from the thickness of the muscles at rest, 8 to 10 mm | when a cleft opens again, and what is counted to a joint |
| reach of the contact `REACH` | 0.3 mm | what the muscles are meshed too wide | higher presses at rest |
| cubes `SIDE` | 8 mm | technical choice | halved for the check of refinement |

## Run it

```sh
uv run python -m pipeline tissue                                    # all regions: work out, judge, fit (hours)
uv run python -m pipeline tissue --region arm                       # one region; only what changed is worked out
uv run python -m pipeline tissue --region arm --only solve,judge    # without a new fit
uv run python -m pipeline tissue --region arm --only solve --set activation   # the pilot's activations
uv run python -m pipeline tissue --region arm --only prove          # finer cubes, shorter steps, the way back, thrice
uv run python -m pipeline tissue --region arm --only bench          # cold, and twenty times warm
uv run python -m pipeline tissue --body female                      # the other body, in folders of its own
uv run python -m pipeline all --no-runtime                          # build with it, export and check
uv run python -m pipeline verify --only tissue,shapes               # the checks of its result alone
uv run pytest tests/test_tissue_*.py tests/test_forms.py
```

Every place is kept in `build/tissue/<region>/` under all that it was worked out from, so a run that was stopped goes on, and a change of numbers begins at the last result. Between regions nothing is shared but the rest: a change to one leaves the others as they are.

## Judged by

Set on 2026-12-28, before anything was fitted, and not to be moved to pass. For each structure, pose, body and platform:

| | Limit |
|---|---|
| volume of a muscle's belly | within 2 % |
| J of the elements off 1, 99th percentile | 8 % |
| tetrahedra inside out or flat | 0 |
| a fixed end off its place, after export | 0.2 mm |
| faces that cut, bodies inside others, depth | 0 |
| exported surface off the solved one, 95th percentile and most | 1 and 3 mm |
| unbalanced force, last move, at rest | 1e-4, 1e-5 |
| halved cubes, halved steps, twice the steps, a wider region | surface 0.5 mm (95th percentile), reactions 5 % |
| fibres that reach the end they lead to, calf | 99 % |

The poses stand with their `regions` in `rig/tissue.yaml`: those of the two pilots, those that weights and shapes may be fitted to, and some kept back until the last check, with six whole movements.

## State

2026-12-28, 23:00.

- **The solver** brings every bend tried so far to its end: the elbow to 135 degrees, the knee to 160, the arm to 70 to the side.
- **Solved poses** of the male body, under every limit: 15 of 34 of the arm, 7 of 30 of the leg. Hip (19) and shoulder (24) begin anew, as the thigh got its sleeve and the parts of a muscle were joined. They lie in `build/`, not in git.
- **Weights and shapes:** a trial fit of arm and leg with six shapes each went through GLB, USDZ and the viewer. With ten shapes the poses it was fitted to were within 0.4 mm (95th percentile) and 1.4 at most; those kept back between them were 2 to 2.5 mm off, so poses were added in between.
- **Not begun:** the female body, the proofs (finer cubes, the way back, three equal runs, times), RealityKit, the C code with another compiler than GCC.
