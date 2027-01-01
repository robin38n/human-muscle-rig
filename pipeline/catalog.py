import functools
from dataclasses import dataclass

from . import tables
from .paths import CATALOG

SHOWN_WITH = {"face_muscles": "muscles", "face_bones": "bones", "face_connective": "connective",
              "face_shell": "shell"}  # fmt: skip
LAYERS = ("muscles", "bones", "connective", "shell")
CELL_RANGES = {
    "bones": ((0, 112),),
    "muscles": ((128, 384), (420, 480)),
    "connective": ((384, 420),),
    "shell": ((480, 496),),
}
PALETTE_CELLS = 512
LANGUAGES = ("la", "en", "de")
VARIANTS = ("full", "lite")


def in_layer(cell, layer):
    return any(lo <= cell < hi for lo, hi in CELL_RANGES[layer])


@dataclass(frozen=True)
class Part:
    element: str
    name: str
    key: str = ""

    @property
    def older(self):
        return self.element.startswith("FMA")


@dataclass(frozen=True)
class Structure:
    id: str
    cell: int
    layer: str
    side: str
    group: str
    names: dict
    parts: tuple[Part, ...] = ()
    generate: str | None = None
    min_thickness_mm: float = 0.0
    smooth: float = 0.0
    own_mesh: bool = False
    under_skin_mm: float = 0.0
    color: tuple | None = None
    triangle_mm2: float = 0.0
    edge_mm: float = 0.0
    hole_mm: float = 0.0
    torn_mm: float = 0.0
    bends: tuple = ()
    cover_mm: float = 0.0
    join_mm: float = 0.0
    grow_mm: float = 0.0
    beside: str | None = None
    down_to: float | None = None
    meets: bool = False
    lies: dict | None = None
    flush: dict | None = None
    clings: dict | None = None
    laps: dict | None = None
    tucks: dict | None = None
    hem: dict | None = None
    unfold: dict | None = None
    stands_out: dict | None = None
    joints: tuple = ()
    surface: tuple = ()
    variants: tuple = VARIANTS
    continuous: bool = False

    @property
    def paired(self):
        return self.side == "paired"

    @property
    def instances(self):
        if self.paired:
            return [(f"{self.id}_r", self.cell, "r"), (f"{self.id}_l", self.cell + 1, "l")]
        return [(self.id, self.cell, "m")]


def load(path=CATALOG / "structures.yaml"):
    return list(_structures(path))


@functools.cache
def of_a_face():
    spec, every = tables.read(CATALOG / "structures.yaml")["face"], load()
    if unknown := set(spec["structures"]) - {s.id for s in every}:
        raise ValueError(f"face: no structure {sorted(unknown)[0]!r}")
    return {s.id for s in every if s.group in spec["groups"] or s.id in spec["structures"]}


@tables.once
def _structures(path):
    raw = tables.read(path)["structures"]
    structures, seen_ids, seen_cells = [], set(), {}
    for entry in raw:
        entry = dict(entry)
        parts = tuple(Part(**p) for p in entry.pop("parts", []))
        known = {k: entry.pop(k) for k in ("id", "cell", "layer", "side", "group", "names")}
        s = Structure(
            **known,
            parts=parts,
            generate=entry.pop("generate", None),
            min_thickness_mm=entry.pop("min_thickness_mm", 0.0),
            smooth=entry.pop("smooth", 0.0),
            own_mesh=entry.pop("own_mesh", False),
            under_skin_mm=entry.pop("under_skin_mm", 0.0),
            color=tuple(entry.pop("color")) if "color" in entry else None,
            triangle_mm2=entry.pop("triangle_mm2", 0.0),
            edge_mm=entry.pop("edge_mm", 0.0),
            hole_mm=entry.pop("hole_mm", 0.0),
            torn_mm=entry.pop("torn_mm", 0.0),
            bends=tuple(entry.pop("bends", ())),
            cover_mm=entry.pop("cover_mm", 0.0),
            join_mm=entry.pop("join_mm", 0.0),
            grow_mm=entry.pop("grow_mm", 0.0),
            beside=entry.pop("beside", None),
            down_to=entry.pop("down_to", None),
            meets=entry.pop("meets", False),
            **{
                key: entry.pop(key, None)
                for key in ("lies", "flush", "clings", "laps", "tucks", "hem", "unfold", "stands_out")
            },
            joints=tuple(entry.pop("joints", ())),
            surface=tuple(entry.pop("surface", ())),
            variants=tuple(entry.pop("variants", VARIANTS)),
            continuous=entry.pop("continuous", False),
        )
        if entry:
            raise ValueError(f"{s.id}: unknown keys {sorted(entry)}")
        if s.id in seen_ids:
            raise ValueError(f"duplicate structure id {s.id}")
        seen_ids.add(s.id)
        if s.layer not in LAYERS or s.side not in ("paired", "midline"):
            raise ValueError(f"{s.id}: bad layer or side")
        ranges = ", ".join(f"{lo}-{hi - 1}" for lo, hi in CELL_RANGES[s.layer])
        for instance, cell, _ in s.instances:
            if not in_layer(cell, s.layer):
                raise ValueError(f"{instance}: cell {cell} outside the {s.layer} range {ranges}")
            if cell in seen_cells:
                raise ValueError(f"{instance}: cell {cell} already used by {seen_cells[cell]}")
            seen_cells[cell] = instance
        if set(s.names) != set(LANGUAGES) or not all(s.names.values()):
            raise ValueError(f"{s.id}: names must cover {LANGUAGES}")
        if not s.variants or set(s.variants) - set(VARIANTS):
            raise ValueError(f"{s.id}: variants must be some of {VARIANTS}")
        if s.bends and s.meets:
            raise ValueError(f"{s.id}: a structure that meets in the middle has no bends")
        if not s.parts and not s.generate and "full" in s.variants:
            raise ValueError(f"{s.id}: needs parts or a generator")
        structures.append(s)
    layer_of = {s.id: s.layer for s in structures}
    for s in structures:
        for cover in s.surface:
            if layer_of.get(cover) != "connective":
                raise ValueError(f"{s.id}: surface {cover!r} is not a connective structure")
    return tuple(structures)


def colors():
    return {cell: s.color for s in load() if s.color for _, cell, _ in s.instances}


def groups():
    return _groups(CATALOG / "groups.yaml")


@tables.once
def _groups(path):
    return tables.read(path)["groups"]


def surfaces(structures):
    by_id = {s.id: s for s in structures}
    return {
        instance: [
            (cover, cell)
            for sid in s.surface
            for cover, cell, cover_side in by_id[sid].instances
            if side == "m" or cover_side in (side, "m")
        ]
        for s in structures
        for instance, _, side in s.instances
    }
