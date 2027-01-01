import contextlib
import dataclasses
import os
import pickle
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from multiprocessing import get_context

import numpy as np

from .. import kept, parallel
from ..paths import BUILD
from ..tree import Tree
from . import anatomy, areolar, cage, cells, device, equilibrium, expel, fibres, law, region, rest, wrap

KEPT = BUILD / "tissue"
VERSION = 35
LOAD = 30.0
FIRST, MOST = 0.5, 8.0
TRIES = 2
BACK = 3.0
DEEP = 8.0
DETOUR, BETWEEN = 1e3, (0.2, 0.4, 0.6, 0.8)


@dataclass
class Place:
    angles: tuple
    load: object
    x: np.ndarray
    r: np.ndarray
    report: equilibrium.Report
    given: list = field(default_factory=list)
    source: tuple | None = None
    key: str = ""
    frame: tuple | None = None
    warm: bool = False

    @property
    def id(self):
        return self.angles, self.load

    @property
    def reached(self):
        return self.report.settled and self.report.at == 1.0

    @property
    def stands(self):
        return self.reached and all(one.joint for one in self.given)


def named(place):
    angles, load = place
    return "_".join([str(load), *(f"{a:g}" for a in angles)])


def far(a, b):
    number = lambda load: load if isinstance(load, (int, float)) else 0.0  # noqa: E731
    load = 0.0 if a[1] == b[1] else abs(number(a[1]) - number(b[1])) or 1.0
    return float(np.linalg.norm([*np.subtract(a[0], b[0]), LOAD * load]))


SHAPING = {
    areolar: ("PULL", "NEAR", "COMES", "FAR", "ASIDE", "RING", "STRIDES"),
    cage: ("FINE", "LEAST"),
    cells: ("SPARE", "TOE", "FLAT"),
    expel: ("SIDE", "COARSE", "CLEAR", "STEP", "ROOM", "THROUGH", "ASIDE", "STAYS", "RIM"),
    equilibrium: ("FORCE", "MOVE", "STILL", "BOND", "RIM", "HOLD", "CONTACT", "WHOLE", "DRAWN", "HARDER", "HARDEST",
                  "STUCK", "CREEPS", "PATIENCE", "ROUND", "ENOUGH", "SOON", "NEAR", "NEARLY", "DAMPING",
                  "BLENDS", "LEVELS"),
    law: ("TOE", "TAUT"),
    fibres: ("FAINT", "FAINT_FLOW", "BINS", "BELLY", "TENDON", "ALONG", "ACROSS"),
    region: ("MU", "FIBRE", "TENDON_MATRIX", "TENDON_FIBRE", "FASCIA", "THICK", "SUPPLE", "BULK", "LOOSE", "FIRM",
             "REACH", "CLEFT", "PARTLY", "GIVES", "ROUND", "CRUSH", "CLEAR", "SHUT", "FINER", "OPENS",
             "SHORTEST", "LONGEST", "TONE", "WAKING", "MOST", "LEAST", "TOUCHING", "BRIDGE", "FREE", "PARTED",
             "TIGHT"),
    wrap: ("ROUND", "ALONG", "OFF"),
}  # fmt: skip


def numbers():
    return {f"{module.__name__}.{name}": getattr(module, name) for module, names in SHAPING.items() for name in names}


def build(name, halves=None, log=print, side=None, spec=None):
    spec = spec or anatomy.table()["regions"][name]
    before, half = (anatomy.stilled(one, spec.get("still", {})) for one in halves or rest.load(log=log))
    poses = region.poses_of(spec, "pilot", "fit", "held")
    given = spec["wraps"], spec["turns"], side or spec["side"]
    others = spec.get("active", ()), spec["beside"], spec.get("opens", region.OPENS), spec.get("tone", region.TONE)
    others += (spec.get("crowded", ()), spec.get("refine"), spec.get("shared_pins", False), spec.get("reinforce"))
    others += spec.get("half_side", ()), spec.get("slide")
    with device.on("cpu"):
        return region.build(half, spec["soft"], spec["bones"], poses, *given, log, before, *others)


def _parts(own):
    s = own.system
    shapes = [(b.name, b.V, b.F, b.cells.corners, b.cells.volume, b.nodes, b.share, b.bound) for b in s.softs]
    bones = [(b.name, b.V, b.F) for b in s.bones]
    crowded = [own.crowded] if getattr(own, "crowded", None) else []
    given = s.on.tied, s.on.reach, own.tone, s.of_soft, s.core, s.on.gives, *crowded
    return shapes, bones, *given


def _stamp(own):
    base = kept.key(VERSION, numbers(), *_parts(own), getattr(own, "reinforce", {}))
    return kept.key(base, own.start_key) if getattr(own, "start_key", "") else base


def _layout(own):
    s = own.system
    return kept.key(_parts(own), s.X, s.held, own.turns)


def _frame(own):
    s, own_nodes = own.system, np.zeros(own.system.n, np.int16)
    for k, nodes in enumerate(s.of_soft):
        own_nodes[nodes] = k
    on = s.cells.corners >= 0
    middle = np.where(on[..., None], s.X[s.cells.corners], 0).sum(1) / on.sum(1)[:, None]
    cube = np.repeat(np.arange(len(s.softs), dtype=np.int16), np.diff(s.first_cell))
    return [b.name for b in s.softs], own_nodes, s.X.astype(np.float32), cube, middle.astype(np.float32)


def _matches(before, now):
    near = Tree(before).query(now)[1]
    if len(now) == len(before) and np.array_equal(before, before[near]):
        return np.arange(len(near))
    for i in np.flatnonzero(np.bincount(near) > 1):
        previous = np.flatnonzero((before == before[i]).all(1))
        active = np.flatnonzero(near == i)
        if len(active) == len(previous):
            near[active] = previous
    return near


def carried(place, own):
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
        for group, points, to, source in ((1, 2, x, place.x), (3, 4, r, place.r)):
            ours, theirs = np.flatnonzero(now[group] == k), np.flatnonzero(before[group] == j)
            if not len(ours):
                continue
            if not len(theirs):
                return None
            a, b = now[points][ours], before[points][theirs]
            if np.array_equal(a, b):
                to[ours] = source[theirs]
                continue
            near = _matches(b, a)
            to[ours] = source[theirs[near]]
            if group == 1:
                to[ours] += a.astype(float) - b[near]
    return dataclasses.replace(place, x=x, r=r, frame=now)


def _inputs(own, place, source):
    way, told = own.way(source.id, source.r, place), ()
    if place[1] not in ("reference", "passive"):
        told = region.FULL, own.active
    return place, [way(q) for q in (0.0, 0.5, 1.0)], *told


def _way_key(source, inputs):
    return kept.key(source.id, kept.key("", "", *inputs))


def _key(stamp, own, place, source):
    inputs = _inputs(own, place, source)
    starts = getattr(own, "start_keys", None)
    if starts and place[1] == "reference" and not source.given:
        seed = starts.get(_way_key(source, inputs))
        if seed:
            stamp = kept.key(stamp, seed)
    return kept.key(stamp, source.key, *inputs)


def _result_key(key, given):
    return kept.key(key, "restore contacts before settling") if key and given else key


def _route(own, place, source):
    return _way_key(source, _inputs(own, place, source))


def save_starts(name, folder=None, *, restored=None):
    folder = folder or KEPT / name
    own, found = kept_places(name, folder)
    checked = {}

    def ready(p):
        if p.load != "reference" or not p.stands:
            return False
        if not p.given:
            return True
        if restored is None:
            return False
        if p.id not in checked:
            checked[p.id] = restored(own, p)
        return checked[p.id]

    arrays = {}
    for p in found.values():
        if not p.source or not ready(p):
            continue
        source = found[p.source]
        if not ready(source):
            continue
        way = _route(own, p.id, source)
        arrays["x" + way], arrays["r" + way] = p.x, p.r
    path = folder / "starts.npz"
    pending = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        with pending.open("wb") as stream:
            np.savez(stream, layout=_layout(own), **arrays)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return len(arrays) // 2


def _starts(own, path):
    with np.load(path, allow_pickle=False) as arrays:
        if str(arrays["layout"]) != _layout(own):
            raise ValueError(f"{path}: different rest geometry, attachments or grid")
        out = {}
        shape = own.none().shape
        for key in sorted(k[1:] for k in arrays.files if k.startswith("x")):
            x, r = arrays["x" + key], arrays["r" + key]
            if x.shape != own.system.X.shape or r.shape != shape or not np.isfinite(x).all():
                raise ValueError(f"{path}: invalid starting positions")
            if not ((r >= region.LEAST) & (r <= 1)).all():
                raise ValueError(f"{path}: invalid starting lengths")
            out[key] = x, r
    return out


def at_rest(own, load="reference", key=""):
    angles, report = tuple(0.0 for _ in own.turns), equilibrium.Report(1.0, True)
    return Place(angles, load, own.system.X, own.none(), report, key=key)


_open = {}


def _save(path, value, protocol=4):
    pending = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        with pending.open("wb", buffering=1 << 20) as stream:
            pickle.dump(value, stream, protocol=protocol)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _read_region(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def _region(path):
    if _open.get("path") != path:
        _open.clear()
        anatomy.release()
        _open.update(path=path, region=_read_region(path))
        for box in _open["region"].cages.values():
            box.member = None
    return _open["region"]


def _reach(path, place, source, key, before=None):
    own, count, begin = _region(path), [0], time.perf_counter()

    def log(report):
        count[0] += 1
        if count[0] % 10 == 0:
            told = " ".join(f"{(1 - report.at) * a + report.at * b:.1f}" for a, b in zip(source.angles, place[0]))
            print(f"    {path.parent.name} {named(place)}: at {told}, {report.contacts} contacts, gap "
                  f"{report.gap * 1e3:.4f} mm, {time.perf_counter() - begin:.0f}s", flush=True)  # fmt: skip

    return reach(own, place, source, key, before, log=log)


def reach(own, place, source, key="", before=None, **steps):
    begin, system, count = time.perf_counter(), own.system, [0, 0]
    way, size = own.way(source.id, source.r, place), max(far(place, source.id), 1e-9)
    taut, tell, frame = place[1] != "passive", steps.pop("log", None), _frame(own)

    def made(x, load, report, warm=False):
        report = dataclasses.replace(report, seconds=time.perf_counter() - begin)
        r = load.r if load else (1 - report.at) * source.r + report.at * own.none()
        return Place(
            *place, x, r, report, list(system.given), source.id, _result_key(key, system.given), frame, warm=warm
        )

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
                return made(found[0], load, found[1], warm=True), f"{found[1].steps} steps from before"
        system.begin(source.given)
        own.hold(source.r)
        load = region.Taut(own, source.r, source.id, place) if taut else None
        usual = {"step": min(FIRST / size, 1.0), "most": min(MOST / size, 1.0), "yielding": True}
        *_, (_, x, report) = system.follow(way, source.x, log=log, load=load, shut=own.shut, **usual | steps)
        return made(x, load, report), f"{count[0]} places on the way, {count[1]} steps"


def _undone(p, q):
    return sum(abs(b) - (min(abs(a), abs(b)) if a * b > 0 else 0.0) for a, b in zip(p[0], q[0]))


def _deeper(p, q, deep):
    return abs(max(p[0][0] - deep, 0.0) - max(q[0][0] - deep, 0.0)) * (1 + 1e-3 * float(np.abs(p[0][1:]).sum()))


def plan(places, done, barred=(), deep=np.inf, passes=None):
    left = {n: p for n, p in enumerate(places) if p not in done}
    known, best, out, looked = list(done), {}, [], {}

    def nearer(n, sources):
        p = left[n]
        for q in sources:
            if (p, q) not in barred:
                cost = far(p, q) + BACK * _undone(p, q) + DEEP * _deeper(p, q, deep)
                cost += DETOUR * (not looked.get((p, q), True))
                if n not in best or cost < best[n][0]:
                    best[n] = cost, q

    for n in left:
        nearer(n, known)
    while best:
        n = min(best, key=lambda i: (best[i][0], i))
        p, q = left[n], best.pop(n)[1]
        if passes and (p, q) not in looked:
            looked[p, q] = passes(p, q)
            nearer(n, known)
            continue
        del left[n]
        out.append((p, q))
        known.append(p)
        for n in left:
            nearer(n, [p])
    return out


def _chains(ways):
    of, out = dict(ways), {}
    for place in of:
        long = 1
        while place in of and out.get(place, 0) < long:
            out[place], place, long = long, of[place], long + 1
    return out


def places_of(spec, sets, load="reference"):
    out = [(tuple(map(float, a)), load) for kind in sets if kind != "activation" for a in spec.get(kind, ())]
    if "activation" in sets:
        out += [(tuple(map(float, angles)), float(a)) for a in spec["activation"] for angles in spec["pilot"]]
    rest = {(tuple(0.0 for _ in spec["turns"]), given) for given in ("reference", "passive", 0.0)}
    return [p for p in dict.fromkeys(out) if p not in rest]


STAGES = ("pilot", "fit", "held"), ("more",), ("moves",), ("activation",)
ALL = tuple(kind for stage in STAGES[:3] for kind in stage)


class _Work:
    starts = None

    def __init__(self, name, sets, load, side, folder, log, warm=False, halves=None):
        self.name, self.log, self.busy = name, log, set()
        self.folder = folder or KEPT / name
        self.folder.mkdir(parents=True, exist_ok=True)
        self.own = build(name, halves=halves, log=log, side=side)
        if warm:
            self.starts = _starts(self.own, self.folder / "starts.npz")
            self.own.start_keys = {way: kept.key(x, r) for way, (x, r) in self.starts.items()}
            log(f"  {name}: {len(self.starts)} earlier positions available as starting points")
        self.stamp, self.path = _stamp(self.own), self.folder / "region.pkl"
        self.own.system.matrix = self.own.system._order = None
        _save(self.path, self.own, pickle.HIGHEST_PROTOCOL)
        start = load if load in ("reference", "passive") else 0.0
        loads = dict.fromkeys((start, *((0.0,) * ("activation" in sets))))
        self.done = {p.id: p for p in (at_rest(self.own, given, self.stamp) for given in loads)}
        self.barred, self.missed, self.looked, spec = set(), {}, set(), anatomy.table()["regions"][name]
        self.deep = spec.get("deep", np.inf)
        self.ways = self._laid(spec, sets, load)
        self.wanted = [place for place, _ in self.ways]

    def _laid(self, spec, sets, load):
        of, known = {}, dict(self.done)
        for place in places_of(spec, ("blocked",), load):
            if not self._without_room(place):
                raise ValueError(f"{self.name} {named(place)}: its bones have room, so it is not blocked")
        for stage in STAGES:
            if stage != ("activation",) or "activation" in sets:
                places = [p for p in places_of(spec, stage, load) if p not in known and not self._without_room(p)]
                of |= dict(plan(places, known, deep=self.deep, passes=self._passes))
                known |= dict.fromkeys(places)
        asked, on = [p for p in places_of(spec, sets, load) if p in of], set()
        for place in asked:
            while place in of and place not in on:
                on.add(place)
                place = of[place]
        ways = [(place, source) for place, source in of.items() if place in on]
        return sorted(ways, key=lambda way: -max(way[0][0][0] - self.deep, 0.0))

    def _passes(self, place, source):
        here, there = np.array(source[0]), np.array(place[0])

        def met(shares):
            every = (self.own.clash(tuple(here + share * (there - here)), walls=True) for share in shares)
            return {frozenset(pair) for pairs in every for pair in pairs}

        return met(BETWEEN) <= met((0, 1))

    def _without_room(self, place):
        pairs = sorted({tuple(sorted(pair)) for pair in self.own.clash(place[0])})
        if pairs:
            start = next(iter(self.done.values()))
            why = "no room, " + ", ".join(f"{one} and {other} lie in each other" for one, other in pairs)
            report, key = equilibrium.Report(0.0, False, why), _key(self.stamp, self.own, place, start)
            self.missed[place] = found = Place(*place, start.x, start.r, report, source=start.id, key=key)
            _save(self.folder / f"{named(place)}.pkl", found)
            self.log(f"  {self.name} {named(place)}: {_told(found)}")
        return bool(pairs)

    def noted(self, place, found):
        if found.reached:
            self.done[place] = found
        else:
            self.barred.add((place, found.source))
            self.missed[place] = found

    def ready(self):
        while True:
            out = []
            for place, source in self.ways:
                if (
                    source not in self.done
                    or place in self.busy
                    or place in self.done
                    or (place, source) in self.barred
                ):
                    continue
                if self._kept(place, source):
                    break
                out.append((place, source))
            else:
                asked = [p for p in self.wanted if p not in self.done and self.tried(p) < TRIES]
                if out or self.busy or not self.barred or not asked:
                    return out
                self.ways = plan(asked, sorted(self.done, key=named), self.barred, self.deep, self._passes)
                if not self.ways:
                    return []

    def _kept(self, place, source):
        if (place, source) in self.looked:
            return False
        self.looked.add((place, source))
        file = self.folder / f"{named(place)}.pkl"
        held = pickle.loads(file.read_bytes()) if file.exists() else None
        if held and held.source != source:
            prior = self.folder / "first" / file.name
            if prior.exists():
                held = pickle.loads(prior.read_bytes())
        key = _key(self.stamp, self.own, place, self.done[source])
        if not held or held.source != source or held.key != _result_key(key, held.given):
            return False
        self.noted(place, held)
        self.log(f"  {self.name} {named(place)}: kept, {'at rest' if held.reached else held.report.why}")
        return True

    def job(self, place, source):
        begin, before = self.done[source], None
        if self.starts and place[1] == "reference" and not begin.given:
            before = self.starts.get(_route(self.own, place, begin))
        if before is not None:
            before = Place(*place, *before, equilibrium.Report(0.0, False, "initial estimate"))
        return self.path, place, begin, _key(self.stamp, self.own, place, begin), before

    def tried(self, place):
        return sum(place == p for p, _ in self.barred)

    def came(self, place, source, found, told):
        path = self.folder / f"{named(place)}.pkl"
        if place in self.missed:
            first = self.folder / "first"
            first.mkdir(exist_ok=True)
            _save(first / path.name, self.missed[place])
        _save(path, found)
        self.noted(place, found)
        self.log(f"  {self.name} {named(place)} from {named(source)}: {_told(found)}; {told}")

    def places(self):
        return {**{p: q for p, q in self.missed.items() if p not in self.done}, **self.done}


def _longest_first(works):
    every = []
    for work in works:
        ready = work.ready()
        long = _chains(work.ways) if ready else {}
        every += [(long[place], float(np.linalg.norm(place[0])), (work, place, source)) for place, source in ready]
    return [asked for *_, asked in sorted(every, key=lambda one: one[:2], reverse=True)]


def _crews(workers, stack):
    on_card = device.on_card(workers)
    for many, left, start in ((on_card, 0, None), (workers - on_card, on_card, on_card and device.without_card)):
        if many:
            pool = ProcessPoolExecutor(many, get_context("spawn"), start or None)
            yield stack.enter_context(pool), many, left


def run(
    names,
    sets=ALL,
    load="reference",
    workers=None,
    log=print,
    side=None,
    folder=None,
    threads=1,
    keep_regions=True,
    warm=False,
):
    works, halves = [], None
    for name in names:
        if halves is None:
            halves = rest.load(log=log)
        work = _Work(name, sets, load, side, folder, log, warm, halves)
        if not keep_regions and all(place[1] != "passive" for place in work.wanted):
            motion = work.own.motion
            if work.starts:
                motion.start_keys = work.own.start_keys
            work.own = motion
            anatomy.release()
        works.append(work)
    del halves
    workers = workers or parallel.jobs()
    given = {"PIPELINE_JOBS": str(threads), "OPENBLAS_NUM_THREADS": str(threads)}
    before, running = {k: os.environ.get(k) for k in given}, {}
    os.environ.update(given)
    try:
        with contextlib.ExitStack() as stack:
            crews = list(_crews(workers, stack))
            while True:
                for pool, many, left in crews:
                    while [own for own, *_ in running.values()].count(pool) < many:
                        if len(ready := _longest_first(works)) <= left:
                            break
                        work, place, source = ready[-1 if left else 0]
                        work.busy.add(place)
                        running[pool.submit(_reach, *work.job(place, source))] = pool, work, place, source
                if not running:
                    break
                for future in wait(running, return_when=FIRST_COMPLETED).done:
                    _, work, place, source = running.pop(future)
                    work.busy.discard(place)
                    work.came(place, source, *future.result())
    finally:
        for k, v in before.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    return {work.name: (work.own if keep_regions else None, work.places()) for work in works}


def kept_places(name, folder=None):
    folder = folder or KEPT / name
    own = _read_region(folder / "region.pkl")
    stamp = _stamp(own)
    found = {place.id: place for load in ("reference", "passive", 0.0) for place in (at_rest(own, load, stamp),)}
    left = [pickle.loads(p.read_bytes()) for p in sorted(folder.glob("*.pkl")) if p.name != "region.pkl"]
    while True:
        on = [
            p.source in found
            and found[p.source].reached
            and p.key == _result_key(_key(stamp, own, p.id, found[p.source]), p.given)
            for p in left
        ]
        if not any(on):
            return own, found
        found |= {p.id: p for p, good in zip(left, on) if good}
        left = [p for p, good in zip(left, on) if not good]


def _told(place):
    r = place.report
    how = "at rest" if place.reached else f"NOT REACHED, {r.at} of the way: {r.why}"
    given = f", {len(place.given)} contacts given up" if place.given else ""
    given += f", {sum(one.joint for one in place.given)} of them in joints" if place.given else ""
    return (f"{how} in {r.seconds:.0f}s, least J {r.least_volume:.4g}, gap {r.gap * 1e3:.4f} mm, "
            f"slip {r.slip * 1e3:.3f} mm{given}")  # fmt: skip
