# human-muscle-rig

The rig's own concepts, one word each, as the code, the docs and the commits use them.

## Language

**Release files**:
The models, clips, setups and metadata a build writes for apps to ship.

**Placed motion**:
Poses and clips placed on the built models and not written as **release files**.

**Kept result**:
What a piece of work made, taken as it is while the code that ran and the files it read are as they were.
_Avoid_: cache

**Check run**:
One run of chosen checks over one source, the **release files** or the **placed motion**, giving each check's result.
_Avoid_: judge

**Figure**:
One body as the viewer shows it: posed, holding, on its equipment, coloured, in one or both of its models.
_Avoid_: partner

**Reference runtime**:
The viewer's code in `viewer/src/engine/` that places, holds and plays poses and clips by the pipeline's rules, and that ports are written after.

**ADR**:
One file of `docs/adr/`: a decision with its reasons, read-only once accepted, cited in docs as "ADR N" by the number of its file. Code cites none, because a decision that is replaced gets a new number.

**Other side**:
The mirror image of a pose or clip: files keep one side of a one-sided movement, the **side written**.
_Avoid_: flipped

**Other body**:
The body beside the one being worked on, in the comparison of the sexes or about to take its place: it follows its view and shows what its own data has of it.

**Pane layout**:
How the viewer's stage is split, one figure, the two models of a body or the two bodies side by side, and what each pane shows.

**Own pose**:
A pose set by hand in the viewer: its angles, what holds it in place and the limbs that bend to their holds, else standing on the floor, and the pose it started from.

**Passage**:
The way of a figure from what it shows to the pose or clip chosen: only drawn, as the choice is the figure's at once.
_Avoid_: tween, cross-fade

**Held frame**:
One frame of a pose or a clip with what holds the body there: its places on their targets, the places held on its own body, or nothing in a flight.

**What a body can take**:
The poses within every range of a rotation, every rule between rotations and every pair of contact shapes (`rig/limits.yaml`, ADR 22); a pose *lies outside* of one of them by so many degrees or metres.
_Avoid_: valid, legal

**Work**:
How hard a muscle works in a pose or at a moment of a movement, as a share of what it can do: worked out from the body's weight, what it touches, what it carries and how it moves.
_Avoid_: activation, load

**Effort**:
How hard each muscle in use works as a clip goes on, as a motion file gives it; at its hardest it has its intensity in `use`.
_Avoid_: activation curve

**Room**:
How far one rotation may go to either side with the others as a pose has them, within what a body can take.
