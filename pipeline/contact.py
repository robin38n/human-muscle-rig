"""Contact sheets: every verification shot as rendered by Blender, three.js and RealityKit, side by side, and as
three.js rendered it before a change where those pictures were put aside (.github/workflows/model.yml)."""

import json

from PIL import Image, ImageDraw

from . import parallel
from .paths import BUILD

SOURCES = (
    ("pipeline reference (Blender)", BUILD / "renders" / "blender"),
    ("GLB in three.js", BUILD / "renders" / "web"),
    ("USDZ in RealityKit", BUILD / "verify" / "realitykit"),
)
LITE_SOURCES = (
    ("pipeline reference (Blender)", BUILD / "renders" / "blender"),
    ("lighter GLB in three.js", BUILD / "renders" / "web"),
    ("lighter USDZ in RealityKit", BUILD / "verify" / "realitykit-lite"),
)
BEFORE = ("three.js before the change", BUILD / "renders" / "before")
ROWS_PER_SHEET = 3
SCALE = 0.5
LABEL = 18


def _sheet(names, sources):
    cells, size = [], None
    for name in names:
        row = []
        for _, folder in sources:
            path = folder / f"{name}.png"
            image = Image.open(path).convert("RGB") if path.exists() else None
            if image:
                image = image.resize((int(image.width * SCALE), int(image.height * SCALE)), Image.LANCZOS)
                size = image.size
            row.append(image)
        cells.append(row)
    if size is None:
        return None
    width, height = size
    sheet = Image.new("RGB", (width * len(sources), (height + LABEL) * len(names) + LABEL), "white")
    draw = ImageDraw.Draw(sheet)
    for column, (title, _) in enumerate(sources):
        draw.text((column * width + 6, 3), title, fill=(0, 0, 0))
    for r, (name, row) in enumerate(zip(names, cells)):
        top = LABEL + r * (height + LABEL)
        draw.text((6, top + 2), name, fill=(90, 90, 90))
        for column, image in enumerate(row):
            if image:
                sheet.paste(image, (column * width, top + LABEL))
            else:
                draw.text((column * width + 6, top + LABEL + 6), "(missing)", fill=(200, 0, 0))
    return sheet


def there(sources):
    """Of these sources and BEFORE those that have pictures."""
    return [source for source in (*sources, BEFORE) if any(source[1].glob("*.png"))]


def write_sheets(groups, out):
    """Numbered sheets of ROWS_PER_SHEET shots each, one group of (sources, shot names) after the other;
    sheets of an earlier run that this one did not write are removed."""
    out.mkdir(parents=True, exist_ok=True)
    parts = [(shots[part], sources) for sources, shots in groups for part in parallel.runs(len(shots), ROWS_PER_SHEET)]
    sheets = [sheet for sheet in parallel.tmap(lambda part: _sheet(*part), parts) if sheet]
    files = [out / f"contact_{n:02d}.png" for n in range(1, len(sheets) + 1)]
    parallel.tmap(lambda made: made[0].save(made[1]), zip(sheets, files))
    for stale in set(out.glob("contact_*.png")) - set(files):
        stale.unlink()
    return files


def run(log=print):
    spec = json.load(open(BUILD / "verify" / "shots.json"))
    groups = [
        (there(source), [s["name"] for s in spec.get(key, ())])
        for source, key in ((SOURCES, "shots"), (LITE_SOURCES, "lite"))
    ]
    out = BUILD / "renders" / "contact"
    files = write_sheets(groups, out)
    log(f"{len(files)} contact sheets in {out}")
    return files
