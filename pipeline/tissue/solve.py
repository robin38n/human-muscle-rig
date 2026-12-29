"""Works out the regions of rig/tissue.yaml pose by pose and keeps how the tissue came to rest (ADR 64).

A place is a pose of a region under a load. Each is reached from the nearest one reached before, beginning at rest, on
the straight way between them: the places form a tree, and branches of it are worked out beside each other, each in a
process of its own. What came of a place is kept in build/tissue/ under all it was worked out from (`_key`), the ones
that were not reached with the reason, so that a run goes on where the last one ended. `pipeline tissue` runs this and
no other stage does: a region takes hours.
"""

import dataclasses
import os
import pickle
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from multiprocessing import get_context

import numpy as np
from scipy.spatial import cKDTree

from .. import kept, parallel
from ..paths import BUILD
from . import anatomy, areolar, cage, cells, equilibrium, fibres, law, region, rest, wrap

KEPT = BUILD / "tissue"
VERSION = 6  # raised when the same region would come to rest in another form
LOAD = 30.0  # degrees that count as far as a load from none to all does
FIRST, MOST = 0.5, 8.0  # degrees of a path's first and longest step
TRIES = 2  # ways on which a place is tried
BACK = 3.0  # times that a degree counts which a way goes back towards rest
# and one more of a deep bend (`deep` in the table): from 150 to 160 degrees the knee took more than two hours and
# hardly got on, while the foot turned by 60 at 80 degrees in two minutes
DEEP = 8.0


@dataclass
class Place:
    angles: tuple  # degrees by the region's turns
    load: object  # "reference", "passive", or an activation from 0 to 1 (region.Taut)
    x: np.ndarray  # the nodes as they came to rest, or as far as they came
    r: np.ndarray  # (c, 6) the share of its length that the flesh of each element is shortened to by itself there
    report: equilibrium.Report
    given: list = field(default_factory=list)  # contacts given up on all the way from rest
    source: tuple | None = None  # the (angles, load) it was reached from
    key: str = ""
    frame: tuple | None = None  # what it was worked out on (`_frame`)

    @property
    def id(self):
        return self.angles, self.load

    @property
    def reached(self):
        """At rest in the pose that was asked for."""
        return self.report.settled and self.report.at == 1.0

    @property
    def stands(self):
        """Reached, and on a way on which no contact was given up but of flesh that has no room in a joint."""
        return self.reached and all(one.joint for one in self.given)


def named(place):
    angles, load = place
    return "_".join([str(load), *(f"{a:g}" for a in angles)])


def far(a, b):
    """Degrees between two places."""
    number = lambda load: load if isinstance(load, (int, float)) else 0.0  # noqa: E731
    load = 0.0 if a[1] == b[1] else abs(number(a[1]) - number(b[1])) or 1.0
    return float(np.linalg.norm([*np.subtract(a[0], b[0]), LOAD * load]))


SHAPING = {  # the numbers that the form at rest depends on: the others only say how it is reached
    areolar: ("PULL", "NEAR", "COMES", "FAR", "ASIDE", "SLIGHT", "LOOK", "RING", "STRIDES"),
    cage: ("FINE", "LEAST"),
    cells: ("SPARE", "TOE", "FLAT"),
    equilibrium: ("FORCE", "MOVE", "STILL", "BOND", "RIM", "HOLD", "CONTACT", "WHOLE", "DRAWN", "HARDER", "HARDEST",
                  "STUCK", "CREEPS", "PATIENCE", "ROUND", "ENOUGH"),
    law: ("TOE", "TAUT"),
    fibres: ("FAINT", "FAINT_FLOW", "BINS", "BELLY", "TENDON", "ALONG", "ACROSS"),
    region: ("MU", "FIBRE", "TENDON_MATRIX", "TENDON_FIBRE", "FASCIA", "THICK", "BULK", "LOOSE", "FIRM", "REACH",
             "CLEFT", "PARTLY", "GIVES", "ROUND", "CRUSH", "CLEAR", "SHUT", "FACING", "FINER", "OPENS", "SHORTEST",
             "LONGEST", "TONE", "WAKING", "MOST", "LEAST", "TOUCHING", "BRIDGE", "FREE", "WIDER", "WIDENED"),
    wrap: ("ROUND", "ALONG", "OFF"),
}  # fmt: skip


def numbers():
    """The numbers of SHAPING by their names."""
    return {f"{module.__name__}.{name}": getattr(module, name) for module, names in SHAPING.items() for name in names}


def build(name, halves=None, log=print, side=None, spec=None):
    """The region.Region of this name, for all its poses; `halves`: as rest.load gives them; `side`: metres, other cubes
    than the table's; `spec`: another entry than the table's."""
    spec = spec or anatomy.table()["regions"][name]
    before, half = (anatomy.stilled(one, spec.get("still", {})) for one in halves or rest.load(log=log))
    poses = region.poses_of(spec, "pilot", "fit", "held")
    given = spec["wraps"], spec["turns"], side or spec["side"]
    others = spec.get("active", ()), spec["beside"], spec.get("opens", region.OPENS), spec.get("tone", region.TONE)
    others += (spec.get("crowded", ()),)
    return region.build(half, spec["soft"], spec["bones"], poses, *given, log, before, *others)


def _stamp(own):
    """Of a built region: all that its places are worked out from but the pose."""
    s = own.system
    shapes = [(b.name, b.V, b.F, b.cells.corners, b.cells.volume, b.nodes, b.share, b.bound) for b in s.softs]
    bones = [(b.name, b.V, b.F) for b in s.bones]
    crowded = [own.crowded] if getattr(own, "crowded", None) else []  # `yields` tells only of cubes at the surface
    given = s.on.tied, s.on.reach, own.tone, s.of_soft, s.core, s.yields, *crowded
    return kept.key(VERSION, numbers(), shapes, bones, *given)


def _frame(own):
    """(names of the soft bodies, that of each node, the nodes at rest, that of each cube, their middles): by what a
    place is carried on to a region that is meshed a little differently."""
    s, own_nodes = own.system, np.zeros(own.system.n, np.int16)
    for k, nodes in enumerate(s.of_soft):
        own_nodes[nodes] = k
    on = s.cells.corners >= 0
    middle = np.where(on[..., None], s.X[s.cells.corners], 0).sum(1) / on.sum(1)[:, None]
    cube = np.repeat(np.arange(len(s.softs), dtype=np.int16), np.diff(s.first_cell))
    return [b.name for b in s.softs], own_nodes, s.X.astype(np.float32), cube, middle.astype(np.float32)


def carried(place, own):
    """A Place of the same pose, worked out on a region that was meshed a little differently, on this one: every node
    goes as far from where it lay at rest as the nearest of its body did there. None where that says nothing."""
    now, before = _frame(own), place.frame
    if before is None:
        return place if place.x.shape == now[2].shape and place.r.shape == own.none().shape else None
    if all(np.array_equal(a, b) for a, b in zip(now, before)):
        return place
    x, r = own.system.X.copy(), own.none()
    for k, name in enumerate(now[0]):
        if name not in before[0]:
            return None
        j = before[0].index(name)
        for new, old, to, source in ((1, 2, x, place.x - before[2]), (3, 4, r, place.r)):
            ours, theirs = np.flatnonzero(now[new] == k), np.flatnonzero(before[new] == j)
            if len(ours):
                near = cKDTree(before[old][theirs]).query(now[old][ours])[1]
                to[ours] = source[theirs][near] + (x[ours] if new == 1 else 0)
    return dataclasses.replace(place, x=x, r=r, frame=now)


def _key(stamp, own, place, source):
    """Of a place: its region, its way, and the place it began from."""
    way, told = own.way(source.id, source.r, place), ()
    if place[1] not in ("reference", "passive"):
        told = region.FULL, own.active
    return kept.key(stamp, source.key, place, [way(q) for q in (0.0, 0.5, 1.0)], *told)


def at_rest(own, load="reference", key=""):
    """The Place that every way of a region begins at."""
    angles, report = tuple(0.0 for _ in own.turns), equilibrium.Report(1.0, True)
    return Place(angles, load, own.system.X, own.none(), report, key=key)


_open = {}  # the region a worker holds, as it is asked for the places of one after the other


def _region(path):
    if _open.get("path") != path:
        _open.clear()  # one at a time: with several processes they fill the memory
        _open.update(path=path, region=pickle.loads(path.read_bytes()))
        for box in _open["region"].cages.values():  # a way asks for no voxels, and they are half of it
            box.member = None
    return _open["region"]


def _reach(path, place, source, key, before=None):
    """`reach` in a worker, which tells every tenth place on the way."""
    own, count, begin = _region(path), [0], time.perf_counter()

    def log(report):
        count[0] += 1
        if count[0] % 10 == 0:
            told = " ".join(f"{(1 - report.at) * a + report.at * b:.1f}" for a, b in zip(source.angles, place[0]))
            print(f"    {path.parent.name} {named(place)}: at {told}, {report.contacts} contacts, gap "
                  f"{report.gap * 1e3:.4f} mm, {time.perf_counter() - begin:.0f}s", flush=True)  # fmt: skip

    return reach(own, place, source, key, before, log=log)


def reach(own, place, source, key="", before=None, **steps):
    """Works out a place of a region from another; (Place, what it took). `before`: the same place as it was worked out
    from other numbers, from where it is tried first; `steps`: as `System.follow` takes them, in place of the usual."""
    begin, system, count = time.perf_counter(), own.system, [0, 0]
    way, size = own.way(source.id, source.r, place), max(far(place, source.id), 1e-9)
    taut, tell, frame = place[1] != "passive", steps.pop("log", None), _frame(own)

    def made(x, load, report):
        report = dataclasses.replace(report, seconds=time.perf_counter() - begin)
        r = load.r if load else (1 - report.at) * source.r + report.at * own.none()
        return Place(*place, x, r, report, list(system.given), source.id, key, frame)

    def log(report):
        count[0], count[1] = count[0] + 1, count[1] + report.steps
        if tell:
            tell(report)

    with parallel.pooled():
        if before is not None and (before := carried(before, own)) is not None:
            system.begin(source.given)
            own.hold(before.r)
            load = region.Taut(own, before.r, source.id, place) if taut else None
            if found := system.again(before.x, own.matrices(place[0]), load, shut=own.shut):
                return made(found[0], load, found[1]), f"{found[1].steps} steps from before"
        system.begin(source.given)
        own.hold(source.r)
        load = region.Taut(own, source.r, source.id, place) if taut else None
        usual = {"step": min(FIRST / size, 1.0), "most": min(MOST / size, 1.0), "yielding": True}
        *_, (_, x, report) = system.follow(way, source.x, log=log, load=load, shut=own.shut, **usual | steps)
        return made(x, load, report), f"{count[0]} places on the way, {count[1]} steps"


def _undone(p, q):
    """The degrees of the place q that a way from there to p takes back."""
    return sum(abs(b) - (min(abs(a), abs(b)) if a * b > 0 else 0.0) for a, b in zip(p[0], q[0]))


def _deeper(p, q, deep):
    """The degrees between two places that a region's first turn goes beyond `deep`, and next to nothing more for what
    the others are turned by at the first: of two that cost alike the one with these at rest is gone to first."""
    return abs(max(p[0][0] - deep, 0.0) - max(q[0][0] - deep, 0.0)) * (1 + 1e-3 * float(np.abs(p[0][1:]).sum()))


def plan(places, done, barred=(), deep=np.inf):
    """[(place, the one it is reached from)] in the order in which they can be, each from the nearest: the least tree
    over the places from those that are `done`, without the ways `barred`. It leads away from rest where it can (BACK):
    a muscle that a deep bend has squeezed out to one side may stay there on the way back, and a pose that is reached
    that way does not fit those beside it. Nor does it go into a deep bend (`deep` degrees of the first turn) more
    often than it has to (DEEP): there the other joint is turned."""
    # Keep each target's best way so far. Only the newly reached place can improve it. On a tie take the
    # earlier source and then choose among equally near targets in their original order, as in a full search.
    left = {n: p for n, p in enumerate(places) if p not in done}
    sources, best, out = list(done), {}, []
    while left:
        for n, p in left.items():
            for q in sources:
                if (p, q) in barred:
                    continue
                cost = far(p, q) + BACK * _undone(p, q) + DEEP * _deeper(p, q, deep)
                if n not in best or cost < best[n][0]:
                    best[n] = cost, q
        if not best:
            break
        n = min(best, key=lambda i: (best[i][0], i))
        p = left.pop(n)
        out.append((p, best.pop(n)[1]))
        sources = [p]
    return out


def places_of(spec, sets, load="reference"):
    """The places of a region's sets of poses under a load; those of `pilot` with `activation` under each of its."""
    out = [(tuple(map(float, a)), load) for kind in sets if kind != "activation" for a in spec.get(kind, ())]
    if "activation" in sets:
        out += [(tuple(map(float, angles)), float(a)) for a in spec["activation"] for angles in spec["pilot"]]
    rest = {(tuple(0.0 for _ in spec["turns"]), given) for given in {load, 0.0}}
    return [p for p in dict.fromkeys(out) if p not in rest]


# The order in which the sets of a region's table are hung into its tree. Each is hung onto what stands before it, so
# that poses may come to `more` or `moves` and every other is still reached the way it was: a place reached another way
# ends a little elsewhere, and would have to be worked out again with all that lead on from it
STAGES = ("pilot", "fit", "held"), ("more",), ("moves",), ("activation",)
ALL = tuple(kind for stage in STAGES[:3] for kind in stage)


class _Work:
    """What there is to do of one region: its places, those that are done, and what became of the others."""

    def __init__(self, name, sets, load, side, folder, log):
        self.name, self.log, self.busy = name, log, set()
        self.folder = folder or KEPT / name
        self.folder.mkdir(parents=True, exist_ok=True)
        self.own = build(name, log=log, side=side)
        self.stamp, self.path = _stamp(self.own), self.folder / "region.pkl"
        self.own.system.matrix = self.own.system._order = None
        self.path.write_bytes(pickle.dumps(self.own, protocol=pickle.HIGHEST_PROTOCOL))
        loads = dict.fromkeys((load, *((0.0,) * ("activation" in sets))))
        self.done = {p.id: p for p in (at_rest(self.own, given, self.stamp) for given in loads)}
        self.barred, self.missed, spec = set(), {}, anatomy.table()["regions"][name]
        self.deep = spec.get("deep", np.inf)
        self.ways = self._laid(spec, sets, load)
        self.wanted = [place for place, _ in self.ways]

    def _laid(self, spec, sets, load):
        """The ways to the places of the `sets` that were asked for, out of the tree of all that the table has."""
        of, known = {}, dict(self.done)
        for stage in STAGES:
            if stage != ("activation",) or "activation" in sets:
                places = [p for p in places_of(spec, stage, load) if p not in known and not self._without_room(p)]
                of |= dict(plan(places, known, deep=self.deep))
                known |= dict.fromkeys(places)
        asked, on = [p for p in places_of(spec, sets, load) if p in of], set()
        for place in asked:
            while place in of and place not in on:  # and what lies on the way there
                on.add(place)
                place = of[place]
        ways = [(place, source) for place, source in of.items() if place in on]
        # what leads into the deep bend is begun first: the way there takes longest, and it is one after the other
        return sorted(ways, key=lambda way: -max(way[0][0][0] - self.deep, 0.0))

    def _without_room(self, place):
        """Whether two bones that no joint closes lie in each other in a place. No way is begun to it then, and it is
        kept as missed for that reason."""
        pairs = sorted({tuple(sorted(pair)) for pair in self.own.clash(place[0])})
        if pairs:
            start = next(iter(self.done.values()))
            why = "no room, " + ", ".join(f"{one} and {other} lie in each other" for one, other in pairs)
            report, key = equilibrium.Report(0.0, False, why), _key(self.stamp, self.own, place, start)
            self.missed[place] = found = Place(*place, start.x, start.r, report, source=start.id, key=key)
            (self.folder / f"{named(place)}.pkl").write_bytes(pickle.dumps(found, protocol=4))
            self.log(f"  {self.name} {named(place)}: {_told(found)}")
        return bool(pairs)

    def noted(self, place, found):
        if found.reached:
            self.done[place] = found
        else:  # another way is tried, from the next nearest place, and that is all
            self.barred.add((place, found.source))
            self.missed[place] = found

    def next(self):
        """(place, source, what `_reach` takes) of one that can be worked out now, None for none; what is kept is taken
        on the way there. Which place each is reached from is laid down at the start, whichever worker is done first, as
        another way there ends a little elsewhere. What failed is tried another way once nothing else is left to do."""
        while True:
            for place, source in self.ways:
                if (
                    source not in self.done
                    or place in self.busy
                    or place in self.done
                    or (place, source) in self.barred
                ):
                    continue
                file = self.folder / f"{named(place)}.pkl"
                key = _key(self.stamp, self.own, place, self.done[source])
                held = pickle.loads(file.read_bytes()) if file.exists() else None
                if held and held.key == key and held.source == source:
                    self.noted(place, held)
                    self.log(f"  {self.name} {named(place)}: kept, {'at rest' if held.reached else held.report.why}")
                    break  # and looked for anew
                return place, source, (self.path, place, self.done[source], key)
            else:
                asked = [p for p in self.wanted if p not in self.done and self.tried(p) < TRIES]
                if self.busy or not self.barred or not asked:
                    return None
                self.ways = plan(asked, sorted(self.done, key=named), self.barred, self.deep)
                if not self.ways:
                    return None

    def tried(self, place):
        return sum(place == p for p, _ in self.barred)

    def came(self, place, source, found, told):
        (self.folder / f"{named(place)}.pkl").write_bytes(pickle.dumps(found, protocol=4))
        self.noted(place, found)
        self.log(f"  {self.name} {named(place)} from {named(source)}: {_told(found)}; {told}")

    def share(self):
        """How many are at it, with one more, for each place that is left."""
        left = sum(p not in self.done and self.tried(p) < TRIES for p in self.wanted)
        return (len(self.busy) + 1) / (1 + left)

    def places(self):
        return {**{p: q for p, q in self.missed.items() if p not in self.done}, **self.done}


def run(names, sets=ALL, load="reference", workers=None, log=print, side=None, folder=None, threads=1):
    """{name: (the region, {(angles, load): Place})} of some regions, each place worked out or taken as it was kept.
    `workers` places at a time, PIPELINE_JOBS or half the cores, each some 0.7 GB and with so many `threads`:
    three with one each get on half as fast again as one with four."""
    works = [_Work(name, sets, load, side, folder, log) for name in names]
    workers = workers or parallel.jobs()
    given = {"PIPELINE_JOBS": str(threads), "OPENBLAS_NUM_THREADS": str(threads)}
    before, running = {k: os.environ.get(k) for k in given}, {}
    os.environ.update(given)  # what the workers start with
    try:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            while True:
                while len(running) < workers:  # first the region with the most left for each that is at it
                    ready = ((work, work.next()) for work in sorted(works, key=_Work.share))
                    work, asked = next(((work, asked) for work, asked in ready if asked), (None, None))
                    if work is None:
                        break
                    place, source, given_ = asked
                    work.busy.add(place)
                    running[pool.submit(_reach, *given_)] = work, place, source
                if not running:
                    break
                for future in wait(running, return_when=FIRST_COMPLETED).done:
                    work, place, source = running.pop(future)
                    work.busy.discard(place)
                    work.came(place, source, *future.result())
    finally:
        for k, v in before.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    return {work.name: (work.own, work.places()) for work in works}


def kept_places(name, folder=None):
    """(the region, {(angles, load): Place}) as `run` left them: every place that this very region was worked out in, on
    a way of such places."""
    folder = folder or KEPT / name
    own = pickle.loads((folder / "region.pkl").read_bytes())
    stamp = _stamp(own)
    found = {place.id: place for load in ("reference", "passive", 0.0) for place in (at_rest(own, load, stamp),)}
    left = [pickle.loads(p.read_bytes()) for p in sorted(folder.glob("*.pkl")) if p.name != "region.pkl"]
    while True:
        on = [p.source in found and found[p.source].reached and p.key == _key(stamp, own, p.id, found[p.source])
              for p in left]  # fmt: skip
        if not any(on):
            return own, found
        found |= {p.id: p for p, good in zip(left, on) if good}
        left = [p for p, good in zip(left, on) if not good]


def _told(place):
    r = place.report
    how = "at rest" if place.reached else f"NOT REACHED, {r.at:.3f} of the way: {r.why}"
    given = f", {len(place.given)} contacts given up" if place.given else ""
    given += f", {sum(one.joint for one in place.given)} of them in joints" if place.given else ""
    return (f"{how} in {r.seconds:.0f}s, least J {r.least_volume:.2f}, gap {r.gap * 1e3:.4f} mm, "
            f"slip {r.slip * 1e3:.3f} mm{given}")  # fmt: skip
