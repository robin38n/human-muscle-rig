"""A region of the figure made ready to be moved: whole muscles in cages, fixed, joined and beside each other (ADR 62).

The tissue is told by four numbers, of which only the ratios shape it: nothing but the bones drives it, so the shear
stiffness MU sets the size of the forces and not the form. Forces are therefore no estimate of what a muscle pulls.
"""

import itertools
from dataclasses import dataclass, field, replace
from typing import ClassVar

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .. import catalog, meshops, pose, stretch
from ..forms import spec_of
from . import anatomy, areolar, cage, cells, equilibrium, fibres, law, measure, sheet, touch, wrap

SIDE = 0.008  # metres, cubes of the cages
# Pa and ratios to it; technical choices, none of them measured on this figure
MU = 1000.0  # shear stiffness of the muscle's matrix
FIBRE = 5.0  # pull of the muscle's passive fibres
# A tendon beside the muscle, a hundredth as stiff as a body's: enough that under the tone hardly one is drawn out by
# more than 1 %, as that of the calf by 0.8 under a tenth of its load (Maganaris 2002, Journal of Biomechanics 35:
# 1639-1646). With 1000 that of the long head of the biceps gave 20 mm with the arm 45 degrees to the side, and the
# belly slid off the shoulder, now 1
TENDON_MATRIX, TENDON_FIBRE = 5.0, 10000.0
# shear stiffness beside the muscle's, and metres: a sleeve that hardly gives. The layer round flesh that gives (GIVES)
# has them too, against creases alone: squeezed out between bones such flesh crumpled, each time another way. With it
# the knee at 100 degrees has 70 edges bent by over 40 degrees instead of 143
FASCIA, THICK = 300.0, 0.001
BULK = 900.0  # against a change of volume; 1 % of it costs what a shear of three times the length does
# Shares of that which each tetrahedron keeps by itself: of any change, and of what goes beyond cells.SPARE. With 0.4
# for any change a muscle bent as if it were 15 to 40 times as stiff. With 8 for what goes beyond, single ones between
# the two ends of pronator teres were 12.4 % off with the elbow at 120 degrees (99th percentile), with 32 9.1 and with
# 64 8.1, while every cube kept its volume; 8 are allowed. That was with a TOE of 0.02: over 0.08 it takes three times
# as much to hold as hard there. With 256 they were 9.0 % off at 135 degrees, with 1024 7.2 in no more time
LOOSE, FIRM = 0.003, 2048.0
REACH = 0.0003  # metres from which on surfaces are pressed apart, less where they lie closer at rest
# Metres between two bones that move against each other below which, in one of a region's poses, the flesh between them
# stands for what a body has in its joints: the lattice gave that space to the muscle beside it. A cube with so much of
# such flesh has only the share GIVES of a muscle's stiffness, so that it lets itself be squeezed out
CLEFT, PARTLY, GIVES = 0.002, 0.3, 0.02
ROUND = 0.008  # metres from a bone within which flesh is taken to go along with it
# metres to which such a bone may come to a point fixed to another in some pose. Not much more: the tip of the elbow
# lies little further from the humerus at rest, and the triceps is fixed to it. With 2 mm its rim was drawn under the
# humerus from 60 degrees on, as the surfaces were moved apart after that was measured
CRUSH = 0.003
CLEAR = 0.012  # metres of a muscle that stay free between points fixed to bones that move against each other
JOINED = 0.02  # metres between two bones at rest up to which a joint may close them
# metres between two bones that move by themselves below which nothing is asked to keep clear of them, in the pose they
# are in, nor where one lies in the other: a body has cartilage and capsule there, the figure muscle, which was caught
SHUT, FACING = 0.002, 0.5  # and the cosine of the angle within which one faces the other
# the same two from which on their faces are asked for again on the way: with one limit for both a tenth of those of the
# shoulder blade came and went with every degree, and what lay there was let go, met again and drawn out until no step
# was left. And those within which, whichever way a face looks, there is no room for flesh that gives either, which lies
# up to 10 mm thick at rest: the shoulder blade leaves 2 to 7 mm over the ribs
WIDER = {"parted": (0.004, 0.25), "tight": (0.008, -1.0)}
# what counts between two walls: neighbours that are held stiff, but are flesh and would give. At 160 degrees those that
# go with the shin and those of the thigh come within 0.4 mm, and biceps femoris lies between them
WIDENED = {"closed": "parted", "parted": "tight", "tight": "tight"}
# metres, the longest side of a bone's faces there, and of a wall's where another comes near: each is let go or held as
# a whole, by its middle, and with sides of up to 15 mm the triceps stayed caught in the humerus under two of them as
# the elbow bent. Of the muscles that go with the shin two thirds of the faces had a corner over 8 mm from the middle
FINER = 0.003
OPENS = 0.004  # metres to a bone that moves against it from which on a wall is open, unless the table says more
# What a fibre between two fixed points is taken to be able to do over a region's poses: it shortens to this share of
# its length at rest and lengthens to that many times it. A technical bound; beyond it the point is taken to slide
SHORTEST, LONGEST = 0.5, 1.6
# The reference load: the share of its length by which a muscle between bones that are turned against each other is
# shorter by itself than it is in the tissue, where its section is as in the mean (`_Tone`), and the degrees of that
# turn over which this comes in from nothing at rest. So it pulls a little, always as much. How much is taken from how
# far a tendon stands off the joint: with the elbow at 90 degrees that of the biceps passes 47 mm from its axis, as on
# ten arms (47 +- 4 at 88 degrees; Murray 2002, Journal of Biomechanics 35: 19-26). With 0.06 it was 41, with 0.30 49.
# With 0.03 biceps femoris lay in a hook round the head of the calf, 22 mm from the knee's axis at 90 degrees; with
# this it runs straight to the fibula, 39 mm off
TONE, WAKING = 0.15, 30.0
MOST, FREE = 0.50, 0.1  # that share at most, where a muscle is thin; the share of the potential that counts as an end
LEAST = 0.5  # share of its length to which a muscle shortens by itself at most under that load
# r_min of specification 3.2, the share to which a muscle would shorten at full activation if nothing held it. A
# technical choice, as nothing tells it for this figure: with the pose held, a belly draws its tendon out by less
FULL = 0.8
# metres below which two surfaces count as not come apart at rest: the contact would begin at less than half of that,
# and nothing but steps of its size would bring the bones on
TOUCHING = 0.00005
BRIDGE = 0.03  # metres between two parts of a muscle up to which a tendon is taken to have been lost there
# share of the greatest distance from its insertion from which on what joins a tendon is where its fibres begin
FAR = 0.85


def poses_of(spec, *kinds):
    """The poses of a region of rig/tissue.yaml."""
    return [spec_of(spec["turns"], angles) for kind in kinds for angles in spec[kind]]


@dataclass
class Region:
    system: equilibrium.System
    names: list  # the soft structures, in the order of the system's bodies
    bones: list  # and after them the walls beside it
    half: anatomy.Half
    cages: dict
    fibres: dict
    unclear: dict = field(default_factory=dict)  # {(body, body): points whose contact is left out, as they still cross}
    bridges: dict = field(default_factory=dict)  # {structure: [metres of each gap a tendon was put into]}
    wraps: list = field(default_factory=list)  # the sleeves of fascia, soft bodies after the muscles
    turns: list = field(default_factory=list)  # joint.rotation of the angles its poses are told by
    evens: dict = field(default_factory=dict)  # {structure: its fibres.Even}
    tones: dict = field(default_factory=dict)  # {structure: its _Tone}
    # {structure: (its origin, its insertion)}, each [(the numbers of bones it is fixed to, the share (c, 6) that this
    # place has of each element)], a place for all bones that move alike
    held: dict = field(default_factory=dict)
    gives: dict = field(default_factory=dict)  # {structure: (c,) the share of a muscle's stiffness that its cubes have}
    active: list = field(default_factory=list)  # the structures that an activation shortens
    joints: list = field(default_factory=list)  # [(bone, bone)] by number, of those that come near each other
    tone: float = TONE  # by what share of its length a muscle between turned bones is shorter by itself
    crowded: list = field(default_factory=list)  # [(bone, bone, share)] that its poses bring too near to each other
    _looked: ClassVar = None, ()  # the pose that `shut` was last asked for, and what lies near what there

    def __getstate__(self):
        return {key: value for key, value in vars(self).items() if key != "_looked"}

    def matrices(self, angles):
        """What takes the region's bones from rest to a pose, given by its turns."""
        return self.half.bone_matrices(self.bones, pose.matrices(self.half.skeleton, spec_of(self.turns, angles)))

    def clash(self, angles):
        """[(bone, bone)] of those further than JOINED from each other at rest of which one lies in the other in a pose.
        Nothing between them has any room there, however it moves. With the arm drawn to the chest the elbow came to
        lie in the ribs, and the way there got on by a tenth of a degree in a quarter of an hour."""
        T, bones, out = self.matrices(angles), self.half.bones, []
        layer = {s.id: s.layer for s in catalog.load()}
        for a, b in self.joints:
            one, other = self.bones[a], self.bones[b]
            if any(layer.get(name.partition("/")[0]) != "bones" for name in (one, other)):
                continue  # a wall gives
            (V, _), (W, G), M = bones[one], bones[other], np.linalg.solve(T[b], T[a])
            at = V @ M[:3, :3].T + M[:3, 3]  # as the other bone sees it
            at = at[((at >= W.min(0)) & (at <= W.max(0))).all(1)]
            if len(at) and (measure.winding(at, W, G) > 0.5).any() and anatomy.away(V, W, G).min() > JOINED:
                out.append((one, other))
        return out

    def shut(self, T, how="closed"):
        """(f,) of all faces of the surfaces those of a bone that lie under another, one that moves against it: nearer
        to it than SHUT and facing it (FACING), or as WIDER says, or inside it, with the bones at T. What faces outward
        beside such a place still holds what comes along there: with every face within SHUT left out, plantaris and
        popliteus slid over the rim of the tibia into it as the knee bent, 17 mm at 160 degrees."""
        out, widest = np.zeros(len(self.system.on.faces), bool), "tight" if how == "tight" else "parted"
        key = widest, np.asarray(T).tobytes()
        if key != self._looked[0]:  # a place that was looked at tells of all that is less wide as well
            self._looked = key, [self._facing(T, *joint, widest) for joint in self.joints]
        for (a, b), (faces, far, across, size, inside) in zip(self.joints, self._looked[1]):
            reach, facing = self._within(a, b, how)
            under = far < reach
            if facing > -1:  # tight includes even a face pointing straight away
                under[under] = across[under] > facing * size[under] * far[under]
            out[faces[under | inside]] = True
        return out

    def _within(self, a, b, how):
        """(metres, cosine) within which the faces of the bone a count as under b (`shut`): between walls wider."""
        walls = self.system.bones[a].name.startswith("beside/") and self.bones[b].startswith("beside/")
        return WIDER.get(WIDENED[how] if walls else how, (SHUT, FACING))

    def _facing(self, T, a, b, how):
        """Of the faces of the bone a near b, as wide as `shut` asks for `how`: (which of all, metres to it, how far
        that way goes along with the face's outward one, times its size, that size, whether it lies inside)."""
        s, one, (W, G) = self.system, self.system.bones[a], self.half.bones[self.bones[b]]
        reach, M = self._within(a, b, how)[0], np.linalg.solve(T[b], T[a])
        corners = (one.V @ M[:3, :3].T + M[:3, 3])[one.F]  # as the other bone sees them
        at, low, high = corners.mean(1), W.min(0), W.max(0)
        near = np.flatnonzero(((at > low - reach) & (at < high + reach)).all(1))
        if not len(near):
            return near, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, bool)
        at, corners = at[near], corners[near]
        far, place = anatomy.nearest(at, W, G, reach)
        outward = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        inside = ((at >= low) & (at <= high)).all(1)
        inside[inside] = measure.winding(at[inside], W, G) > 0.5
        across = np.einsum("ni,ni->n", outward, np.where(np.isfinite(place), place, at) - at)
        return s.first_face[len(s.softs) + a] + near, far, across, np.linalg.norm(outward, axis=1), inside

    def none(self):
        """(c, 6) the share of its length that the flesh of each element shortens to by itself where nothing does."""
        return np.ones((int(self.system.first_cell[len(self.names)]), 6))

    def reference(self, x, angles):
        """`none` under the declared reference load, in a pose and with the nodes at x: every fibre between bones that
        are turned against each other is by itself `tone` shorter than it is there, and never longer than at rest. So a
        muscle whose ends come together stays taut and does not crumple. That is an assumption for the form: no
        activation is measured or meant. A muscle that is fixed to several bones wakes only as far as each of its fibres
        belongs to those that turn: soleus sleeps as the knee bends, though plantaris, a part of it here, comes from the
        femur."""
        s, out, R = self.system, self.none(), self.matrices(angles)[:, :3, :3]
        for k, name in enumerate(self.names):
            ones, others = self.held[name]
            turned = sum(a * b * _apart(R, one, other) for one, a in ones for other, b in others)
            turned = np.minimum(turned / WAKING, 1.0)
            if np.max(turned) < 1e-6:
                continue
            at = slice(s.first_cell[k], s.first_cell[k + 1])
            F = cells.gradients(s.cells, x, at)
            way = self.fibres[name]
            long = np.linalg.norm(np.einsum("ctij,ctj->cti", F, way.direction), axis=2)
            long = self.evens[name](long / np.cbrt(np.linalg.det(F)))
            own = np.clip((1 - self.tones[name](turned**2 * (3 - 2 * turned))) * long, LEAST, 1.0)
            out[at] = np.where(way.clear & (way.tendon < 1), own, 1.0)
        return out

    def way(self, here, r, there):
        """The path (`System.follow`) from a place (angles by `turns`, load), where the flesh is shortened to `r`, to
        another: straight between the angles. How far the flesh shortens on the way the tissue says itself (`Taut`);
        "passive" it goes back to its length at rest."""

        def at(q):
            T = self.matrices([(1 - q) * a + q * b for a, b in zip(here[0], there[0])])
            return T if there[1] != "passive" else (T, self.shapes((1 - q) * r + q * self.none()))

        return at

    def shapes(self, r):
        """(S, a) of the elements with their flesh shortened to the shares r (c, 6) of its length."""
        s, made = self.system, []
        for k, name in enumerate(self.names):
            own = r[s.first_cell[k] : s.first_cell[k + 1]]
            made.append(_material(self.cages[name], self.fibres[name], own, self.gives[name])[:2])
        return tuple(np.ascontiguousarray(np.concatenate(parts)) for parts in zip(*made))

    def hold(self, r):
        """Shortens the flesh of the region's elements to the shares r (c, 6)."""
        self.system.cells.S, self.system.cells.a = self.shapes(r)


def lost(half, names, ends):
    """["muscle on bone"] of the ends that rig/tissue.yaml names and of which nothing is left that could be held."""
    table = anatomy.table()["ends"]
    return [f"{name} on {partner}" for name in names for end in ("from", "to") for partner in table[name][end]
            if not any(own in ends[name][end] for own in (half.parts(partner) or [partner]))]  # fmt: skip


def _grown(half, names, ends):
    """{(muscle, another of its group): the points of the first that lie on the second} of the groups in
    rig/tissue.yaml: near the common origin or insertion of one that has it, or everywhere."""
    out = {}
    for group in anatomy.table()["grown"].values():
        own = [name for name in group["muscles"] if name in names]
        if len(own) < 2:
            continue
        middle, within = 0.0, group.get("within", np.inf)
        for end in (end for end in ("from", "to") if end in group):
            middle = np.concatenate([half.soft[n][0][p] for n in own for bone, p in ends[n][end].items()
                                     if bone.partition("/")[0] == group[end]]).mean(0)  # fmt: skip
        for one, other in itertools.permutations(own, 2):
            V = half.soft[one][0]
            near = np.flatnonzero(np.linalg.norm(V - middle, axis=1) < within)
            if len(near := near[anatomy.away(V[near], *half.soft[other]) < stretch.CONTACT]):
                out[one, other] = np.union1d(out.get((one, other), near), near)  # two may be of more than one group
    return out


def _apart(R, ones, others):
    """Degrees that any of some bones, whose rotations are R (b, 3, 3), is turned against any of others, at most."""
    turn = np.einsum("aji,bjk->abik", R[ones], R[others])
    cosine = (np.trace(turn, axis1=2, axis2=3) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))).max(initial=0.0))


class _Tone:
    """By how much the flesh of each element of a muscle is shorter by itself than it is in the tissue, for a share of
    the whole tone. The same force goes on along a fibre, and where the muscle is thin its fibres lie closer: the stress
    asked for is as many times that of TONE as the potential of the fibres is steeper than in the mean between the two
    ends (FREE). With the same stress everywhere the thick belly draws in the thin ends, that of the calf by up to a
    millimetre. Where a muscle lies on its bone and is fixed to it all along, as brachialis, little is asked."""

    def __init__(self, way, cage, tone=TONE):
        self.tone, self.most = tone, tone * MOST / TONE
        flesh = cage.filled * way.clear * (1 - way.tendon)
        level = np.nan_to_num(way.potential)[np.maximum(cage.corners, 0)][:, cells.KUHN].mean(2)
        free = flesh * ((level > FREE) & (level < 1 - FREE))
        mean = (way.slope * free).sum() / max(free.sum(), 1e-300)
        self.steep = np.where(flesh > 0, way.slope / max(mean, 1e-300), 0.0)

    @staticmethod
    def _stress(short):
        """Of flesh that is shorter by itself by this share than it is, in MU."""
        long = 1 / (1 - short)
        return FIBRE * law.pull(long - 1)[1] * long + long**2 - 1 / long

    def __call__(self, share):
        short = np.linspace(0, self.most, 201)
        return np.interp(share * self.steep * self._stress(self.tone), self._stress(short), short)


class Taut:
    """The load along a way between two places (angles, load), from where the flesh is shortened to r: what
    `System.follow` asks wherever it has come to. It is the reference load; under an activation from 0 to 1 the
    `active` muscles shorten by what that says instead, whatever length they have: towards FULL."""

    def __init__(self, own, r, here, there):
        self.own, self.r, self.here, self.there = own, r, np.array(here[0], float), np.array(there[0], float)
        self.told, s = [], own.system
        for k, name in enumerate(own.names if there[1] != "reference" else ()):
            if name in own.active:
                at = slice(s.first_cell[k], s.first_cell[k + 1])
                self.told.append((at, r[at].copy(), 1 - there[1] * (1 - FULL)))

    def __call__(self, x, s, still=0.0):
        """(S, a) for the nodes at x and the share s of the way, or None where no element's own length would change by
        more than `still`."""
        r = self.own.reference(x, (1 - s) * self.here + s * self.there)
        for at, before, after in self.told:
            r[at] = (1 - s) * before + s * after
        if np.abs(r - self.r).max() <= still:
            return None
        self.r = r
        return self.own.shapes(r)


def _material(own, way, r=1.0, gives=1.0):
    """(S, a, k, bulk, loose, firm) of the elements of a cage whose flesh is shortened to the share `r`, one number or
    (c, 6). Only the muscle's share is, and only where the direction is clear. `gives`: the share of their stiffness
    that its cubes have, one number or (c,)."""
    w, m = way.tendon, way.direction
    m = np.where(way.clear[..., None], m, [1.0, 0.0, 0.0])
    active = np.where(way.clear, r, 1.0)
    k = np.stack([(1 - w) * FIBRE * MU, w * TENDON_FIBRE * MU], axis=2) * way.clear[..., None]
    taut, beside = law.tendon(m, k[..., 1])
    S = law.matrix((1 - w) * MU, m, active) + (w * TENDON_MATRIX * MU)[..., None, None] * np.eye(3) + beside
    a = np.stack([m / active[..., None], taut], axis=2)
    volume, gives = np.maximum(own.filled.sum(1), 1e-300), np.broadcast_to(gives, len(own.filled))
    mu = ((1 - w) + w * TENDON_MATRIX) * MU
    bulk = BULK * (own.filled * mu).sum(1) / volume * gives
    # flesh that has to give is held by its cube's volume alone, and against being pressed flat (cells.FLAT)
    firm = np.where(gives < 1, 0.0, FIRM * bulk)
    return S * gives[:, None, None, None], a, k * gives[:, None, None], bulk, LOOSE * bulk, firm


def _opened(half, bones, alike, placed, room):
    """The half with its walls (anatomy.beside) open where a bone that moves against them comes nearer than `room` in
    one of the poses (`placed`): it takes along what is fixed to it, and a wall does not give way to that as the muscle
    it stands for would."""
    shapes = dict(half.bones)
    for name in half.parts("beside"):
        (V, F), own = shapes.pop(name), name.partition("/")[2]
        others = [other for other, way in zip(bones, alike) if way != alike[bones.index(own)]]
        stays = _nearest_bone(half, V, own, others, placed) >= room
        if len(F := F[stays[F].all(1)]):
            used, at = np.unique(F, return_inverse=True)
            shapes[name] = V[used], at.reshape(-1, 3)
    return replace(half, bones=shapes)


def _finer(half, bones, alike, placed, within=SHUT):
    """{bone: (vertices, faces)}: the same surfaces of the `bones`, with sides of FINER at most where another, which
    does not move `alike` (b,), comes `within` so many metres or lies over them in one of the poses (`placed`)."""
    out = {}
    for b, name in enumerate(bones):
        (V, F), others = half.bones[name], [other for other, way in zip(bones, alike) if way != alike[b]]
        near = np.ones(len(V), bool)  # the points round which a face may still have to be cut
        while others:
            edges, which = meshops.edges_of(F)
            size = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)
            some = np.flatnonzero((size[which] > FINER).any(1) & near[F].any(1))
            wide = size[which[some]].max(1) * (0.5 if within == SHUT else 2 / 3)  # to the furthest corner at most
            far = _nearest_bone(half, V[F[some]].mean(1), name, others, placed, wide=within + wide.max(initial=0.0))
            some = some[far < within + wide]
            split = np.zeros(len(edges), bool)
            split[which[some]] = True
            if not (split := split & (size > FINER)).any():
                break
            near = np.zeros(len(V) + split.sum(), bool)
            near[F[some]], near[len(V) :] = True, True
            V, F = meshops.halved(V, F, edges, which, split)
        out[name] = V, F
    return out


def _squeezed(half, box, bones, alike, placed, crowded=()):
    """(c,) the cubes of a cage that lie in a joint (CLEFT): the flesh within ROUND goes with the one of the `bones`
    it is nearest to, and in one of the poses (`placed`, the first of them at rest) another, which does not move `alike`
    (b,), leaves no more than that between the two at its place, or lies in the first. `crowded`: [(bone, bone, share)]
    of those that a pose brings so near to each other that what lies between them keeps less than this share of its
    room at rest: there it is flesh in a joint too."""
    cube, tet = np.nonzero(box.filled > 0)
    P = box.X[box.corners[cube[:, None], cells.KUHN[tet]]].mean(1)
    far, own = np.full(len(P), ROUND), np.full(len(P), -1)
    for b, name in enumerate(bones):
        V = half.bones[name][0]
        some = np.flatnonzero(((P > V.min(0) - ROUND) & (P < V.max(0) + ROUND)).all(1))
        if len(some):
            d = anatomy.away(P[some], *half.bones[name])
            d[measure.winding(P[some], *half.bones[name]) > 0.5] *= -1.0  # the middle of a cube that is hardly filled
            nearer = d < far[some]
            far[some[nearer]], own[some[nearer]] = d[nearer], b
    out = np.zeros(len(box.filled))
    for b in np.unique(own[own >= 0]):
        some = np.flatnonzero(own == b)
        others = [name for name, way in zip(bones, alike) if way != alike[b]]
        shut = far[some] + _nearest_bone(half, P[some], bones[b], others, placed, deep=True) < CLEFT
        for *pair, share in crowded:
            mine = bones[b].partition("/")[0]
            them = [name for name in others if {mine, name.partition("/")[0]} == set(pair)]
            at, rest = (half, P[some], bones[b], them), {name: T[:1] for name, T in placed.items()}
            was, least = (np.minimum(_nearest_bone(*at, T, deep=True, wide=0.04), 0.04) for T in (rest, placed))
            shut |= far[some] + least < share * (far[some] + was)
        shut = some[shut]
        out += np.bincount(cube[shut], box.filled[cube[shut], tet[shut]], len(out))
    return out > PARTLY * np.maximum(box.filled.sum(1), 1e-300)


def _beginning(X, start, stop):
    """Of the points `start` that join a tendon to its muscles those furthest from its insertion `stop`, where its
    fibres begin. Soleus is joined to its tendon all along, and a field from there leaves it without any."""
    far = np.linalg.norm(X[start] - X[stop].mean(0), axis=1)
    return start[far >= FAR * far.max()]


def _closest(on, V, reach):
    """Of every point half its distance from what it may touch, at most `reach`: at rest nothing presses."""
    out = np.full(len(V), reach)
    for kind, pairs in zip((touch.FACE, touch.EDGE), touch.near(on, V, 2.5 * reach)[:2]):
        d = touch.distances(kind, V, pairs) * 0.45
        for k in range(4):
            np.minimum.at(out, pairs[:, k], d)
    return out


def _nearest_bone(half, points, own, others, placed, deep=False, wide=0.0):
    """How near (n,) any of the bones `others` comes to points that the bone `own` carries, over the poses; inside one 0
    or, where it is asked how `deep`, so much less; nothing is said of what is further than 2 ROUND or `wide` metres."""
    out, wide = np.full(len(points), np.inf), max(wide, 2 * ROUND)
    for name in others:
        W, F = half.bones[name]
        low, high, back = W.min(0) - wide, W.max(0) + wide, np.linalg.inv(placed[name])
        ways = (back @ placed[own]).reshape(-1, 16)
        for T in ways[np.unique(np.round(ways, 7), axis=0, return_index=True)[1]].reshape(-1, 4, 4):
            at = points @ T[:3, :3].T + T[:3, 3]  # as the other bone sees them
            close = np.flatnonzero(((at > low) & (at < high)).all(1))
            if len(close):
                far = anatomy.away(at[close], W, F)
                far[measure.winding(at[close], W, F) > 0.5] *= -1.0 if deep else 0.0
                out[close] = np.minimum(out[close], far)
    return out


def _joints(half, bones, matrices):
    """[(one, other)] by number of the bones that move against each other in the poses (their matrices (b, 4, 4)) and
    whose boxes come within 2 cm of each other in one of them."""
    alike, out = anatomy.ways(matrices), set()
    corners = [np.array(list(itertools.product(*zip(V.min(0), V.max(0))))) for V, _ in map(half.bones.get, bones)]
    for T in matrices:
        placed = [c @ M[:3, :3].T + M[:3, 3] for c, M in zip(corners, T)]
        low, high = np.array([c.min(0) for c in placed]) - 0.01, np.array([c.max(0) for c in placed]) + 0.01
        for a, b in itertools.permutations(range(len(bones)), 2):
            if alike[a] != alike[b] and (low[a] < high[b]).all() and (low[b] < high[a]).all():
                out.add((a, b))
    return sorted(out)


def _cleared(half, V, ends, bones, placed, short=0.0):
    """The ends without the points that a second of the `bones`, one that moves by itself, comes nearer to than CRUSH in
    one of the poses (`placed`), each point carried by the bone it is fixed to: in the joint, or where the joint closes,
    what is fixed to the one is crushed by the other. Where it does so to nearly all, the few that it covers least stay.
    At rest such a bone stays `short` metres away from an origin, where the table says that it stops that far before the
    joint. And without those nearer than CLEAR to a point fixed to such a bone, as what lies between the two would have
    no length to give: a broad origin does not go on up to the joint. Of two sides the one with more points gives way,
    and never all of them."""
    joint = lambda name: int(half.weights[name].argmax()) if name in half.weights else name  # noqa: E731
    owned = {}
    for end, own in ends.items():
        for name, points in own.items():
            owned.setdefault(joint(name), []).append((end, name, points))
    whole = {j: np.unique(np.concatenate([p for *_, p in parts])) for j, parts in owned.items()}
    kept = dict(whole)
    for j, points in whole.items():
        others = [name for name in bones if joint(name) != j] if not isinstance(j, str) else []
        if others:
            far = _nearest_bone(half, V[points], owned[j][0][1], others, placed, deep=True)
            if short and any(end == "from" for end, *_ in owned[j]):
                gap = np.min([anatomy.away(V[points], *half.bones[name]) for name in others], axis=0)
                far = np.where(gap < short, far - 1.0, far)
            kept[j] = points[(far >= CRUSH) | (far >= np.sort(far)[-min(stretch.MIN_CONTACTS, len(far))])]
    for one, other in itertools.combinations(sorted(whole, key=lambda j: (-len(whole[j]), str(j))), 2):
        if isinstance(one, str) or isinstance(other, str):  # joined to another muscle or a tendon: they go along
            continue
        far = cKDTree(V[kept[other]]).query(V[kept[one]])[0]
        clear = far >= CLEAR
        if clear.sum() < stretch.MIN_CONTACTS:  # both ends are narrow and close: keep what lies furthest off
            clear = far >= np.sort(far)[-min(stretch.MIN_CONTACTS, len(far))]
        kept[one] = kept[one][clear]
    out = {end: {} for end in ends}
    for j, parts in owned.items():
        for end, name, points in parts:
            if len(points := np.intersect1d(points, kept[j])):
                out[end][name] = points
    return out


def _lasting(half, V, ends, placed, whole=()):
    """The ends without the points that no fibre could be fixed at: whose distance from the middle of the other end
    leaves SHORTEST to LONGEST of that at rest in one of the poses (`placed`: {bone: its matrices (q, 4, 4)}). A muscle
    that lies on its bone down to the joint is fixed to it only further up, and slides below (specification 2.3). Not on
    the bones `whole`, where the table says that it is fixed all over."""
    out = {end: dict(own) for end, own in ends.items()}
    for end, other in (("from", "to"), ("to", "from")):
        far = [(name, points) for name, points in out[other].items() if name in placed]
        if not far:
            continue  # joined to another muscle there, which goes along
        anchor = np.concatenate([V[points] for _, points in far])
        carried = [np.einsum("qij,nj->qni", placed[name][:, :3, :3], V[points]) + placed[name][:, None, :3, 3]
                   for name, points in far]  # fmt: skip
        moved = np.concatenate(carried, axis=1).mean(1)
        for name, points in list(out[end].items()):
            if name not in placed or name.partition("/")[0] in whole:
                continue
            T = placed[name]
            way = np.einsum("qij,nj->qni", T[:, :3, :3], V[points]) + T[:, None, :3, 3] - moved[:, None]
            share = np.linalg.norm(way, axis=2) / np.linalg.norm(V[points] - anchor.mean(0), axis=1)
            over = np.maximum(share.max(0) / LONGEST, SHORTEST / share.min(0))
            enough = np.sort(over)[min(stretch.MIN_CONTACTS, len(over)) - 1]  # never all of them
            out[end][name] = points[over <= max(1.0, enough)]
    return out


def _bridged(V, F, ends, step):
    """(places, gaps) of the strands that join what of a surface has no way from one end to the other: the source's thin
    tendons were lost on the lattice in places, and the parts they leave are one muscle. Each strand is the shortest way
    from such a part to the rest; one longer than BRIDGE is not guessed."""
    part = np.zeros(len(V), int)
    part[F.ravel()] = np.repeat(meshops.components(F, len(V)), 3)
    held = {end: set(part[np.concatenate(list(own.values()))].tolist()) for end, own in ends.items()}
    places, gaps = [], []
    for _ in range(int(part.max()) + 1):
        lacking = [p for p in np.unique(part) if not all(p in own for own in held.values())]
        if not lacking or len(np.unique(part)) == 1:
            break
        own = min(lacking, key=lambda p: (part == p).sum())  # the smallest first
        ours, theirs = np.flatnonzero(part == own), np.flatnonzero(part != own)
        far, near = cKDTree(V[theirs]).query(V[ours])
        a, b, gap = V[ours[far.argmin()]], V[theirs[near[far.argmin()]]], float(far.min())
        if gap > BRIDGE:
            raise ValueError(f"a part of it lies {gap * 1e3:.0f} mm from the rest and lacks an end")
        places.append(a + np.linspace(0, 1, int(gap / step) + 2)[:, None] * (b - a))
        gaps.append(gap)
        to = part[theirs[near[far.argmin()]]]
        part[ours] = to
        for own_ends in held.values():
            if own in own_ends:
                own_ends.add(to)
    return np.concatenate(places) if places else np.empty((0, 3)), gaps


def fixed(half, names, bones, poses=()):
    """What a region's muscles are joined to, for its poses (as in rig/motion/): ({structure: its ends}, {(structure,
    point): the bodies it is joined to})."""
    table = anatomy.table()["ends"]
    matrices = [half.bone_matrices(bones, pose.matrices(half.skeleton, spec)) for spec in ({}, *poses)]
    placed = {name: np.array([T[b] for T in matrices]) for b, name in enumerate(bones)}
    ends, joined = {}, {}
    for name in names:
        V = half.soft[name][0]
        lasting = _lasting(half, V, anatomy.ends(half, name, table[name]), placed, table[name].get("whole", ()))
        ends[name] = _cleared(half, V, lasting, bones, placed, table[name].get("short", 0.0))
        for partner, at in (item for own in ends[name].values() for item in own.items()):
            if partner not in bones and partner not in names:
                continue
            for p in at:
                joined.setdefault((name, int(p)), set()).add(partner)
            if partner in half.soft:  # and what of the partner lies on it
                its = half.soft[partner][0]
                near = anatomy.away(its, *half.soft[name]) < stretch.CONTACT
                near &= cKDTree(V[at]).query(its)[0] < CLEAR
                for p in np.flatnonzero(near):
                    joined.setdefault((partner, int(p)), set()).add(name)
    return ends, joined


def _held(half, bones, alike, ends, cages):
    """`Region.held` for the `ends` of some muscles, by the numbers of the `bones` that move `alike` (b,). What ends in
    another muscle or a tendon goes on to where that ends."""
    table = anatomy.table()["ends"]

    def at(partner, end):
        parts = half.parts(partner) or [partner]
        found = {k for k, bone in enumerate(bones) if bone in parts}
        return found or set().union(*(at(next_, end) for next_ in table.get(partner, {}).get(end, ())))

    out = {}
    for name, own in ends.items():
        places = []
        for end in ("from", "to"):
            groups = {}
            for partner, points in own[end].items():
                held = at(partner, end)
                group = groups.setdefault(tuple(sorted({int(alike[k]) for k in held})), (set(), []))
                group[0].update(held)
                group[1].append(cages[name].nodes[points].ravel())
            shares = fibres.shares(cages[name], [np.unique(np.concatenate(nodes)) for _, nodes in groups.values()])
            places.append([(sorted(held), share) for (held, _), share in zip(groups.values(), shares)])
        out[name] = tuple(places)
    return out


def _loose(system, names):
    """The bodies of which a part hangs on nothing: neither on a bone nor on another body."""
    corners = system.cells.corners
    a, b = np.repeat(corners, 8, 1).ravel(), np.tile(corners, (1, 8)).ravel()
    on = (a >= 0) & (b >= 0)
    graph = coo_matrix((np.ones(on.sum()), (a[on], b[on])), shape=(system.n, system.n))
    piece = connected_components(graph, directed=False)[1]
    fixed = np.concatenate([np.flatnonzero(~system.free), system.nodes[system.bonds[:, 0]].ravel()])
    free = np.setdiff1d(piece, piece[fixed])
    return [name for name, own in zip(names, system.of_soft) if np.isin(piece[own], free).any()]


def build(half, names, frame, poses=(), wraps=(), turns=(), side=SIDE, log=print, before=None, active=(), beside=(),
          opens=OPENS, tone=TONE, crowded=()):  # fmt: skip
    """The Region of these soft structures round the bones `frame` (structure ids), to be moved through `poses` (as in
    rig/motion/), which say how far a muscle has to give between its ends. `wraps`: names of the sleeves in
    rig/tissue.yaml; `turns`: what its poses will be told by; `before`: the half before its muscles were moved apart
    (rest.py), which says where they lie on what; `active`: the muscles that an activation shortens; `beside`: those
    that go with the bones as walls (anatomy.beside), `opens`: metres to a bone that moves against them, from which on
    there are none; `tone`: by how much a muscle between turned bones is shorter by itself; `crowded`: bones that the
    poses bring too near to each other (`_squeezed`)."""
    bones = [part for name in frame for part in half.parts(name)]
    placed = [pose.matrices(half.skeleton, spec) for spec in ({}, *poses)]
    own = [half.bone_matrices(bones, M) for M in placed]
    alike, poses_of_bones = anatomy.ways(own), {name: np.array([T[b] for T in own]) for b, name in enumerate(bones)}
    half = _opened(anatomy.beside(half, beside, bones, own), bones, alike, poses_of_bones, opens)
    solid = {**half.bones, **_finer(half, bones, alike, poses_of_bones)}
    walls = {wall: bones.index(wall.partition("/")[2]) for wall in half.parts("beside")}
    placed_walls = {wall: poses_of_bones[bones[b]] for wall, b in walls.items()}
    solid |= _finer(half, list(walls), alike[list(walls.values())], placed_walls, max(far for far, _ in WIDER.values()))
    hard, sleeves = [*bones, *walls], {}
    for name in wraps:
        spec = anatomy.table()["wraps"][name]
        a, b = (half.skeleton.positions[half.skeleton.index(f"{joint}_r")] for joint in spec["along"])
        inside = np.concatenate([half.soft[n][0] for n in names] + [half.bones[p][0] for p in half.parts(spec["bone"])])
        W, G, held = wrap.sleeve(inside, a + spec["from"] * (b - a), a + spec["to"] * (b - a))
        if spec["held"] == "edge":
            held = wrap.edge(np.min([anatomy.away(W, *half.bones[p]) for p in half.parts(spec["bone"])], axis=0))
        sleeves[name] = W, G, held
    softs_ = [*names, *sleeves]
    every = [*softs_, *hard]
    number = {name: k for k, name in enumerate(every)}
    meshes = [*(half.soft[n] for n in names), *(s[:2] for s in sleeves.values()), *(solid[n] for n in hard)]
    starts = np.cumsum([0, *(len(V) for V, _ in meshes)])
    V, body = np.concatenate([V for V, _ in meshes]), np.repeat(np.arange(len(meshes)), np.diff(starts))
    F = np.concatenate([F + s for (_, F), s in zip(meshes, starts)])
    ends, joined = fixed(before or half, names, bones, poses)
    if gone := lost(before or half, names, ends):
        log(f"ends that nothing holds: {', '.join(gone)}")
    grown = _grown(before or half, names, ends)
    for (name, partner), points in grown.items():
        for p in points:
            joined.setdefault((name, int(p)), set()).add(partner)
    tied, unclear = [set() for _ in V], {}
    for (name, p), others in joined.items():
        tied[starts[number[name]] + p].update(number[other] for other in others)
    for name in sleeves:  # made up, and only round the region's own muscles: it passes through what lies beside these
        for own in tied[starts[number[name]] : starts[number[name] + 1]]:
            own.update(range(len(every) - len(hard) + len(bones), len(every)))

    def surfaces(X, reach):
        bond = np.full((len(V), touch.TIES), -1)
        for p, own in enumerate(tied):
            own = sorted(own)[: touch.TIES]
            bond[p, : len(own)] = own
        return touch.Surfaces.of(X, F, body, body >= len(softs_), bond, np.broadcast_to(reach, len(V)))

    on = surfaces(V, REACH)
    left = measure.crossings(on, V)
    for edge, face in left:  # what does not come apart is not asked for contact, and is named
        ours, theirs = on.edges[edge], on.faces[face]
        a, b = int(body[ours[0]]), int(body[theirs[0]])
        key = tuple(sorted((every[a], every[b])))
        unclear.setdefault(key, set()).update([*ours.tolist(), *theirs.tolist()])
        for p in ours:
            tied[p].add(b)
        for p in theirs:
            tied[p].add(a)
    for kind, pairs in zip((touch.FACE, touch.EDGE), touch.near(on, V, TOUCHING)[:2]):
        for pair in pairs[touch.distances(kind, V, pairs) < TOUCHING]:
            ours, theirs = (pair[:1], pair[1:]) if kind == touch.FACE else (pair[:2], pair[2:])
            a, b = int(body[ours[0]]), int(body[theirs[0]])
            unclear.setdefault(tuple(sorted((every[a], every[b]))), set()).update(pair.tolist())
            for p in ours:
                tied[p].add(b)
            for p in theirs:
                tied[p].add(a)
    on = surfaces(V, REACH)
    own = [p for p in range(len(V)) if body[p] < len(softs_)]
    log(f"{len(names)} soft bodies, {len(bones)} bones, {len(left)} crossings at rest")
    reach = _closest(on, V, REACH)
    wide = np.percentile(reach[own] * 1e3, [5, 25, 50])
    log(f"contact begins at {wide[0]:.2f}, {wide[1]:.2f} and {wide[2]:.2f} mm (5, 25, 50 % of the points)")

    softs, cages, ways, bridges, gives = [], {}, {}, {}, {}
    for name in names:
        k = number[name]
        at = slice(starts[k], starts[k + 1])
        X = V[at]
        try:
            also, gaps = _bridged(X, half.soft[name][1], ends[name], side / (2 * cage.FINE))
        except ValueError as problem:
            raise ValueError(f"{name}: {problem}") from None
        if gaps:
            bridges[name] = gaps
        box = cage.around(X, half.soft[name][1], side, also=also)
        held = {end: np.unique(np.concatenate(list(own.values()))) for end, own in ends[name].items()}
        if tendon := name.endswith("tendon"):
            held["from"] = _beginning(X, held["from"], held["to"])
        carried = {end: np.unique(box.nodes[points]) for end, points in held.items()}
        stop = np.setdiff1d(carried["to"], carried["from"])
        fleshy = name in anatomy.table().get("fleshy", ())
        way = fibres.of(box, carried["from"], stop, tendon=1.0 if tendon else 0.0 if fleshy else None)
        bound = np.full(len(X), -1)
        for partner, points in (item for own in ends[name].values() for item in own.items()):
            if partner in half.bones:
                bound[points] = number[partner] - len(softs_)
        gives[name] = np.where(_squeezed(half, box, bones, alike, poses_of_bones, crowded), GIVES, 1.0)
        slack = [part for bone in anatomy.table().get("slack", {}).get(name, ()) for part in half.parts(bone)]
        weak = np.isin(bound, [number[part] - len(softs_) for part in slack if part in number])
        body_ = cells.Cells(box.X, box.corners, box.filled, *_material(box, way, gives=gives[name]))
        softs.append(equilibrium.Soft(name, X, half.soft[name][1], body_, box.nodes, box.share, box.cell,
                                      np.full(len(box.X), -1), bound, weak=weak | (gives[name][box.cell] < 1),
                                      tied=on.tied[at]))  # fmt: skip
        cages[name], ways[name] = box, way
    for name, (_, F_, held) in sleeves.items():
        at = slice(starts[number[name]], starts[number[name] + 1])
        bone = number[half.parts(anatomy.table()["wraps"][name]["bone"])[0]] - len(softs_)
        softs.append(equilibrium.thin(name, V[at], F_, THICK, FASCIA * MU, np.where(held, bone, -1), on.tied[at]))
    glue, first = [], np.cumsum([0, *(len(s.cells.X) for s in softs)])
    links = [(name, *item) for name in names for own in ends[name].values() for item in own.items()]
    for name, partner, points in [*links, *((*pair, points) for pair, points in grown.items())]:
        if partner not in cages:
            continue
        a, b = number[name], number[partner]
        back = grown.get((partner, name), np.flatnonzero((on.tied[starts[b] : starts[b + 1]] == a).any(1)))
        ours, theirs = np.unique(cages[name].nodes[points]), np.unique(cages[partner].nodes[back])
        where = {tuple(q): n for n, q in enumerate(cages[partner].place)}
        both = [(n, where.get(tuple(q))) for n, q in enumerate(cages[name].place)]
        ours, theirs = set(ours.tolist()), set(theirs.tolist())
        glue += [(first[a] + n, first[b] + m) for n, m in both if m is not None and (n in ours or m in theirs)]
    bodies = [equilibrium.Bone(n, *solid[n], on.tied[starts[number[n]] : starts[number[n] + 1]]) for n in hard]
    system = equilibrium.System(softs, bodies, MU, reach, glue)
    given = np.concatenate([gives.get(body_.name, np.ones(len(body_.cells.corners))) for body_ in softs])
    system.yields[: system.soft_points] = given[system.cell[: system.soft_points]] < 1
    flesh = F[body[F[:, 0]] < len(names)]
    system.epimysium = sheet.Epimysium.of(system.rest, flesh, system.yields, THICK, FASCIA * MU)
    drawn = ~system.yields  # what is fixed to a bone, or given no room, is not drawn to what lies beside it
    drawn[system.bonds[:, 0]] = False
    others = [k for k in range(len(every)) if not len(names) <= k < len(softs_)]  # the sleeves are no neighbours
    system.areolar = areolar.Areolar(system.on, system.rest, len(names), others, drawn)
    log(f"{system.n} nodes, {int((system.cells.volume > 0).sum())} tetrahedra, {len(glue)} nodes joined, "
        f"{len(system.bonds)} points bound to bones, {system.start[-1]} points on the surfaces")  # fmt: skip
    still = system.state(system.X, system.points(system.X, np.tile(np.eye(4), (len(hard), 1, 1))), stiffness=False)
    if still.count:
        raise AssertionError(f"{still.count} contacts press at rest")
    if hanging := _loose(system, names):
        raise ValueError(f"a part of {', '.join(hanging)} is fixed to nothing")
    unclear = {k: sorted(v) for k, v in unclear.items()}
    evens = {name: fibres.Even(cages[name], ways[name]) for name in names}
    tones = {name: _Tone(ways[name], cages[name], tone) for name in names}
    held = _held(half, bones, alike, ends, cages)
    joints = _joints(half, hard, [half.bone_matrices(hard, M) for M in placed])
    share = {n: 100 * (cages[n].filled.sum(1) * (gives[n] < 1)).sum() / cages[n].filled.sum() for n in names}
    log("in joints: " + ", ".join(f"{q:.1f} % of {n}" for n, q in share.items() if q > 0.05))
    made = cages, ways, unclear, bridges, list(sleeves), list(turns), evens, tones, held, gives, list(active), joints
    return Region(system, names, hard, half, *made, tone, [list(one) for one in crowded])
