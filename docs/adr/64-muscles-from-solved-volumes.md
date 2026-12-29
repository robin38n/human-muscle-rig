# 64. The limbs' muscles get their shape from volumes solved before a release

Accepted 2026-12-28

Skin weights keep no volume and know no neighbour. With the elbow at 150 degrees one muscle lost half of its volume, and one lay 13 mm deep in another.

**Decision.**
- The muscles of the limbs are solved here, as volumes that come to rest between the moving bones.
- An app gets skin weights and a few shapes. The clips of the files drive the shapes. An app that poses the figure itself computes them from the metadata, or leaves them out.
- The solver is our own code. Its result lies in the repository.
- The elbow pivots about the humeral trochlea. The upper arm and forearm take their axes from the new centre. The solver reports where muscles lack room.

**Rejected.**
- Shapes made by hand: each moves the fault to the next pose.
- A physics engine: its result changes with its version.
- A simulation in the app: too slow on a phone.

**Consequences.** This takes back what [ADR 9](09-shoulder-girdle.md) says of corrective shapes. When a mesh, an attachment or a joint changes, its region is solved again. The solver's forces are no measurements.
