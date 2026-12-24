"""Load and validate the structure catalog."""

import functools
from dataclasses import dataclass, field

from . import tables
from .paths import CATALOG

COVER = ("fat", "skin", "hair")  # the layers over the model's own (cover.py): the skin, the fat beneath it and the hair
# parts of the files that are no choice of their own, but shown with a layer (pack.py)
SHOWN_WITH = {"face_muscles": "muscles", "face_bones": "bones", "face_connective": "connective", "face_shell": "shell",
              "hair": "skin", "head_skin": "skin"}  # fmt: skip
LAYERS = ("muscles", "bones", "connective", "shell", *COVER)
CELL_RANGES = {  # the cells of each layer; a second range is one that was free when the first was used up
    "bones": ((0, 112),),
    "muscles": ((128, 384), (420, 480)),
    "connective": ((384, 420),),
    "shell": ((480, 496),),
    "fat": ((496, 504), (112, 120)),
    "skin": ((504, 512), (120, 124)),
    "hair": ((124, 128),),
}
PALETTE_CELLS = 512
LANGUAGES = ("la", "en", "de")
VARIANTS = ("full", "lite")


def in_layer(cell, layer):
    """Whether a palette cell belongs to a layer."""
    return any(lo <= cell < hi for lo, hi in CELL_RANGES[layer])


@dataclass(frozen=True)
class Part:
    element: str
    name: str
    key: str = ""

    @property
    def older(self):
        """Whether it is a file of release 3.0, named by its FMA ID, and not an element of 4.0."""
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
    smooth: float = 0.0  # extra surface smoothing in voxels (0 = default)
    own_mesh: bool = False  # keeps the source's surface, as the bones do, instead of being meshed from the lattice
    under_skin_mm: float = 0.0  # what the source lets reach its skin is drawn in to lie at least this far under it
    color: tuple | None = None  # default colour, sRGB 0-255, where it is not the layer's
    shade: tuple | None = None  # share of its colour left where it is darkest, by channel, where not model.SHADE_MIN
    fades: tuple | None = None  # (structure, share): from this share of its shades up it passes into that one's colour
    triangle_mm2: float = 0.0  # mean size of its triangles on the full model (0 = its layer's, geometry.TRI_AREA)
    cover_mm: float = 0.0  # a sheet lying on its neighbours wins the voxels it shares with them to this depth
    join_mm: float = 0.0  # parts at most this far apart are joined by what lies between them
    beside: str | None = None  # the structure at whose lateral edge it begins: nearer the midline it is left out
    joints: tuple = ()  # joints this structure may follow (empty = any)
    surface: tuple = ()  # connective structures that light up with it in the normal view
    variants: tuple = VARIANTS  # the models it has surface of its own on
    extra: dict = field(default_factory=dict)

    @property
    def paired(self):
        return self.side == "paired"

    @property
    def instances(self):
        """(instance id, palette cell, side letter) for each side this structure exists on."""
        if self.paired:
            return [(f"{self.id}_r", self.cell, "r"), (f"{self.id}_l", self.cell + 1, "l")]
        return [(self.id, self.cell, "m")]


def load(path=CATALOG / "structures.yaml"):
    """The structures of the catalog, checked."""
    return list(_structures(path))


@functools.cache
def of_a_face():
    """The ids of the structures that a head without a face stands for (`plain` in catalog/skin.yaml)."""
    spec, every = tables.read(CATALOG / "skin.yaml")["plain"]["replaces"], load()
    if unknown := set(spec["structures"]) - {s.id for s in every}:
        raise ValueError(f"plain: no structure {sorted(unknown)[0]!r}")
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
            shade=tuple(entry.pop("shade")) if "shade" in entry else None,
            fades=tuple(entry.pop("fades")) if "fades" in entry else None,
            triangle_mm2=entry.pop("triangle_mm2", 0.0),
            cover_mm=entry.pop("cover_mm", 0.0),
            join_mm=entry.pop("join_mm", 0.0),
            beside=entry.pop("beside", None),
            joints=tuple(entry.pop("joints", ())),
            surface=tuple(entry.pop("surface", ())),
            variants=tuple(entry.pop("variants", VARIANTS)),
            extra=entry,
        )
        if s.extra:
            raise ValueError(f"{s.id}: unknown keys {sorted(s.extra)}")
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
        if not s.parts and not s.generate and "full" in s.variants and s.layer not in COVER:
            raise ValueError(f"{s.id}: needs parts or a generator")
        structures.append(s)
    layer_of = {s.id: s.layer for s in structures}
    for s in structures:
        for cover in s.surface:
            if layer_of.get(cover) != "connective":
                raise ValueError(f"{s.id}: surface {cover!r} is not a connective structure")
    return tuple(structures)


def colors():
    """{palette cell: default colour} of the structures that have one of their own."""
    return {cell: s.color for s in load() if s.color for _, cell, _ in s.instances}


def shades():
    """{palette cell: (share of its colour left where it is darkest, by channel, or None; the cell into whose colour it
    passes, or None; from which share of its shades up)} of the structures that do not darken as the rest."""
    first = {s.id: s.cell for s in load()}
    return {
        cell: (s.shade, first[s.fades[0]] if s.fades else None, s.fades[1] if s.fades else 1.0)
        for s in load()
        if s.shade or s.fades
        for _, cell, _ in s.instances
    }


def groups(path=CATALOG / "groups.yaml"):
    """The groups of the catalog as its file lists them."""
    return _groups(path)


@tables.once
def _groups(path):
    return tables.read(path)["groups"]


def surfaces(structures):
    """{instance id: [(instance id, cell)]}: what lights up in its place where it lies hidden, same body side."""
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
