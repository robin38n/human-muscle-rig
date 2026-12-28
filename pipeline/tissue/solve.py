"""Works out the regions of rig/tissue.yaml pose by pose and keeps how the tissue came to rest (ADR 46).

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

from .. import kept, stretch
from ..paths import BUILD
from . import anatomy, cage, equilibrium, law, region, rest, wrap

KEPT = BUILD / "tissue"
VERSION = 1  # raised when the same region would come to rest in another form
LOAD = 30.0  # degrees that count as far as a load from none to all does
FIRST, MOST = 0.5, 8.0  # degrees of a path's first and longest step
TRIES = 2  # ways on which a place is tried


@dataclass
class Place:
    angles: tuple  # degrees by the region's turns
    load: object  # as of region.Region.shortened
    x: np.ndarray  # the nodes as they came to rest, or as far as they came
    report: equilibrium.Report
    given: list = field(default_factory=list)  # contacts given up on all the way from rest
    source: tuple | None = None  # the (angles, load) it was reached from
    key: str = ""

    @property
    def id(self):
        return self.angles, self.load

    @property
    def reached(self):
        """At rest in the pose that was asked for."""
        return self.report.settled and self.report.at == 1.0

    @property
    def stands(self):
        """Reached, and on a way on which no contact was given up."""
        return self.reached and not self.given


def named(place):
    angles, load = place
    return "_".join([str(load), *(f"{a:g}" for a in angles)])


def far(a, b):
    """Degrees between two places."""
    number = lambda load: load if isinstance(load, (int, float)) else 0.0  # noqa: E731
    load = 0.0 if a[1] == b[1] else abs(number(a[1]) - number(b[1])) or 1.0
    return float(np.linalg.norm([*np.subtract(a[0], b[0]), LOAD * load]))


SHAPING = {  # the numbers that the form at rest depends on: the others only say how it is reached
    cage: ("FINE", "LEAST"),
    equilibrium: ("FORCE", "MOVE", "BOND", "RIM", "CONTACT", "WHOLE"),
    law: ("TOE",),
    region: ("MU", "FIBRE", "TENDON_MATRIX", "TENDON_FIBRE", "FASCIA", "THICK", "BULK", "LOOSE", "REACH", "CLEFT",
             "CRUSH", "CLEAR", "SHORTEST", "LONGEST", "TONE", "LEAST", "TOUCHING", "BRIDGE"),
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
    from .. import model

    paths = stretch.cached_attachments(model.untouched(model.build(log=lambda *_: None)))
    poses = region.poses_of(spec, "pilot", "fit", "held")
    given = spec["wraps"], spec["turns"], side or spec["side"]
    return region.build(half, spec["soft"], spec["bones"], poses, paths, *given, log, before)


def _stamp(own):
    """Of a built region: all that its places are worked out from but the pose."""
    s = own.system
    shapes = [(b.name, b.V, b.F, b.cells.corners, b.cells.volume, b.nodes, b.share, b.bound) for b in s.softs]
    return kept.key(VERSION, numbers(), shapes, [(b.name, b.V, b.F) for b in s.bones], s.on.tied, s.on.reach)


def _key(stamp, own, place, source):
    """Of a place: its region, its way, and the place it began from."""
    way = own.way(source.id, place)
    return kept.key(stamp, source.key, [way(q) for q in (0.0, 0.5, 1.0)])


_open = {}  # the region a worker holds, as it is asked for the places of one after the other


def _region(path):
    if _open.get("path") != path:
        _open.update(path=path, region=pickle.loads(path.read_bytes()))
    return _open["region"]


def _reach(path, place, source, key, before=None):
    """Works out a place from another, in a worker; (Place, what it took). `before`: where the nodes came to rest in the
    same place when it was worked out from other numbers, from where it is tried first."""
    own, begin = _region(path), time.perf_counter()
    own.system.begin(source.given)
    size, count = max(far(place, source.id), 1e-9), [0, 0]
    if before is not None and before.shape == own.system.X.shape:
        found = own.system.again(before, *own.way(source.id, place)(1.0))
        if found:
            x, report = found
            report = dataclasses.replace(report, seconds=time.perf_counter() - begin)
            return Place(*place, x, report, list(own.system.given), source.id, key), f"{report.steps} steps from before"
        own.system.begin(source.given)

    def log(report):
        count[0], count[1] = count[0] + 1, count[1] + report.steps
        if count[0] % 10 == 0:
            told = " ".join(f"{(1 - report.at) * a + report.at * b:.1f}" for a, b in zip(source.angles, place[0]))
            print(f"    {path.parent.name} {named(place)}: at {told}, {report.contacts} contacts, gap "
                  f"{report.gap * 1e3:.4f} mm, {time.perf_counter() - begin:.0f}s", flush=True)  # fmt: skip

    way = own.way(source.id, place)
    steps = dict(step=min(FIRST / size, 1.0), most=min(MOST / size, 1.0), yielding=True, log=log)
    *_, (_, x, report) = own.system.follow(way, source.x, **steps)
    report = dataclasses.replace(report, seconds=time.perf_counter() - begin)
    place = Place(*place, x, report, list(own.system.given), source.id, key)
    return place, f"{count[0]} places on the way, {count[1]} steps"


def plan(places, done, barred=()):
    """[(place, the one it is reached from)] in the order in which they can be, each from the nearest: the least tree
    over the places from those that are `done`, without the ways `barred`."""
    known, left, out = list(done), [p for p in places if p not in done], []
    while left:
        ways = [(far(p, q), n, m) for n, p in enumerate(left) for m, q in enumerate(known) if (p, q) not in barred]
        if not ways:
            break
        _, n, m = min(ways)
        out.append((left[n], known[m]))
        known.append(left.pop(n))
    return out


def places_of(spec, sets, load="reference"):
    """The places of a region's sets of poses under a load; those of `pilot` with `activation` under each of its."""
    out = [(tuple(map(float, angles)), load) for kind in sets if kind != "activation" for angles in spec[kind]]
    if "activation" in sets:
        out += [(tuple(map(float, angles)), float(a)) for a in spec["activation"] for angles in spec["pilot"]]
    rest = {(tuple(0.0 for _ in spec["turns"]), given) for given in {load, 0.0}}
    return [p for p in dict.fromkeys(out) if p not in rest]


ALL = "fit", "pilot", "held"


def run(name, sets=ALL, load="reference", workers=2, log=print, side=None, folder=None, threads=None):
    """{(angles, load): Place} of a region, each worked out or taken as it was kept."""
    folder = folder or KEPT / name
    folder.mkdir(parents=True, exist_ok=True)
    own = build(name, log=log, side=side)
    stamp, path = _stamp(own), folder / "region.pkl"
    own.system.matrix = own.system._order = None
    path.write_bytes(pickle.dumps(own, protocol=pickle.HIGHEST_PROTOCOL))
    spec, still = anatomy.table()["regions"][name], equilibrium.Report(1.0, True)
    begin = (tuple(0.0 for _ in spec["turns"]), load)
    done = {begin: Place(*begin, own.system.X, still, key=stamp)}
    if "activation" in sets:
        done[begin[0], 0.0] = Place(begin[0], 0.0, own.system.X, still, key=stamp)
    wanted, barred, missed = places_of(spec, sets, load), set(), {}
    threads = threads or max(1, (os.cpu_count() or 2) // workers)
    given = {"PIPELINE_JOBS": str(threads), "OPENBLAS_NUM_THREADS": str(threads)}
    before = {k: os.environ.get(k) for k in given}
    os.environ.update(given)  # what the workers start with
    running = {}

    def noted(place, found):
        if found.reached:
            done[place] = found
        else:  # another way is tried, from the next nearest place, and that is all
            barred.add((place, found.source))
            missed[place] = found

    try:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            while True:
                going = {place for place, _ in running.values()}
                asked = [p for p in wanted if sum(p == q for q, _ in barred) < TRIES]
                for place, source in plan(asked, done, barred):
                    if source not in done or place in going:
                        continue
                    key, file = _key(stamp, own, place, done[source]), folder / f"{named(place)}.pkl"
                    held = pickle.loads(file.read_bytes()) if file.exists() else None
                    if held and held.key == key:
                        noted(place, held)
                        log(f"  {name} {named(place)}: kept, {'at rest' if held.reached else held.report.why}")
                        break
                    if len(running) < workers:
                        before = held.x if held and held.reached and not held.given else None
                        running[pool.submit(_reach, path, place, done[source], key, before)] = place, source
                        going.add(place)
                else:
                    if not running:
                        break
                    for future in wait(running, return_when=FIRST_COMPLETED).done:
                        place, source = running.pop(future)
                        found, told = future.result()
                        (folder / f"{named(place)}.pkl").write_bytes(pickle.dumps(found, protocol=4))
                        noted(place, found)
                        log(f"  {name} {named(place)} from {named(source)}: {_told(found)}; {told}")
    finally:
        for k, v in before.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    return own, {**{p: q for p, q in missed.items() if p not in done}, **done}


def kept_places(name, folder=None):
    """(the region, {(angles, load): Place}) as `run` left them: every place that this very region was worked out in, on
    a way of such places."""
    folder = folder or KEPT / name
    own = pickle.loads((folder / "region.pkl").read_bytes())
    stamp, rest, still = _stamp(own), tuple(0.0 for _ in own.turns), equilibrium.Report(1.0, True)
    found = {(rest, load): Place(rest, load, own.system.X, still, key=stamp) for load in ("reference", "passive", 0.0)}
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
    return (f"{how} in {r.seconds:.0f}s, least J {r.least_volume:.2f}, gap {r.gap * 1e3:.4f} mm, "
            f"slip {r.slip * 1e3:.3f} mm{given}")  # fmt: skip
