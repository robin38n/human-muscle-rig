"""Contact sheets: every verification shot as rendered by Blender, three.js and RealityKit, side by side."""

import json

from PIL import Image, ImageDraw

from .paths import BUILD

SOURCES = (
    ("pipeline reference (Blender)", BUILD / "renders" / "blender"),
    ("GLB in three.js", BUILD / "renders" / "web"),
    ("USDZ in RealityKit", BUILD / "verify" / "realitykit"),
)
ROWS_PER_SHEET = 3
SCALE = 0.5
LABEL = 18


def run(log=print):
    shots = [s["name"] for s in json.load(open(BUILD / "verify" / "shots.json"))["shots"]]
    out = BUILD / "renders" / "contact"
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for first in range(0, len(shots), ROWS_PER_SHEET):
        names = shots[first : first + ROWS_PER_SHEET]
        cells, size = [], None
        for name in names:
            row = []
            for _, folder in SOURCES:
                path = folder / f"{name}.png"
                image = Image.open(path).convert("RGB") if path.exists() else None
                if image:
                    image = image.resize((int(image.width * SCALE), int(image.height * SCALE)), Image.LANCZOS)
                    size = image.size
                row.append(image)
            cells.append(row)
        if size is None:
            continue
        width, height = size
        sheet = Image.new("RGB", (width * len(SOURCES), (height + LABEL) * len(names) + LABEL), "white")
        draw = ImageDraw.Draw(sheet)
        for column, (title, _) in enumerate(SOURCES):
            draw.text((column * width + 6, 3), title, fill=(0, 0, 0))
        for r, (name, row) in enumerate(zip(names, cells)):
            top = LABEL + r * (height + LABEL)
            draw.text((6, top + 2), name, fill=(90, 90, 90))
            for column, image in enumerate(row):
                if image:
                    sheet.paste(image, (column * width, top + LABEL))
                else:
                    draw.text((column * width + 6, top + LABEL + 6), "(missing)", fill=(200, 0, 0))
        path = out / f"contact_{first // ROWS_PER_SHEET + 1:02d}.png"
        sheet.save(path)
        files.append(path)
    log(f"{len(files)} contact sheets in {out}")
    return files
