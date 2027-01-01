# 74. Ranges count between the bones and end where people do

Accepted 2027-01-01

Ranges counted from the rest pose, in which elbow and fingers are bent already. So the elbow bent too far and could not be straightened. The arm went further back than measured.

**Decision.**
- The configuration gives a range between the bones, and the bend at rest beside it. The angles of a pose still count from rest.
- The outer end is where nearly all people stop, or where trained people get on average.
- Each body has its own ends where men and women differ.
- This holds for the arm behind the body too. [ADR 39](39-ranges-widen-for-a-case.md) has no exception any more.
- Where the bones meet earlier, the range ends there.
- The sources call a choice what nobody measured.

**Rejected.**
- Moving 0 to the straight joint: every saved angle would mean another pose.
- More for the arm because the blade does not tip: in people it moved too.
- One set of ranges for both bodies: wrong for one of them.

**Consequences.** A far lean over flat palms or a hang with the arms far behind the body lie outside.
