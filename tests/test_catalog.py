import pytest

from pipeline import catalog, tables
from pipeline.paths import CATALOG

ENTRY = """
structures:
  - id: a
    cell: {cell_a}
    layer: muscles
    side: paired
    group: g
    names: {{la: A, en: A, de: A}}
    generate: x
  - id: b
    cell: {cell_b}
    layer: muscles
    side: midline
    group: g
    names: {{la: B, en: B, de: B}}
    generate: x
"""


def write(tmp_path, **cells):
    path = tmp_path / "structures.yaml"
    path.write_text(ENTRY.format(**cells))
    return path


def test_paired_structure_takes_two_cells(tmp_path):
    a, b = catalog.load(write(tmp_path, cell_a=128, cell_b=130))
    assert a.instances == [("a_r", 128, "r"), ("a_l", 129, "l")]
    assert b.instances == [("b", 130, "m")]


def test_cell_collision_with_the_left_twin_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="already used"):
        catalog.load(write(tmp_path, cell_a=128, cell_b=129))


def test_cell_outside_the_layer_range_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="outside the muscles range"):
        catalog.load(write(tmp_path, cell_a=10, cell_b=130))


SURFACE = """
structures:
  - id: deep
    cell: 128
    layer: muscles
    side: paired
    group: g
    names: {{la: A, en: A, de: A}}
    generate: x
    surface: [{cover}]
  - id: sheet
    cell: 384
    layer: connective
    side: paired
    group: g
    names: {{la: B, en: B, de: B}}
    generate: x
  - id: seam
    cell: 386
    layer: connective
    side: midline
    group: g
    names: {{la: C, en: C, de: C}}
    generate: x
"""


def write_surface(tmp_path, cover):
    path = tmp_path / "structures.yaml"
    path.write_text(SURFACE.format(cover=cover))
    return path


def test_surface_stays_on_the_same_body_side(tmp_path):
    structures = catalog.load(write_surface(tmp_path, "sheet, seam"))
    surfaces = catalog.surfaces(structures)
    assert surfaces["deep_r"] == [("sheet_r", 384), ("seam", 386)]
    assert surfaces["deep_l"] == [("sheet_l", 385), ("seam", 386)]
    assert surfaces["sheet_r"] == []


def test_surface_must_be_a_known_connective_structure(tmp_path):
    with pytest.raises(ValueError, match="surface"):
        catalog.load(write_surface(tmp_path, "missing"))
    with pytest.raises(ValueError, match="surface"):
        catalog.load(write_surface(tmp_path, "deep"))


def test_shot_cells_include_the_surface_only_in_the_normal_view(tmp_path):
    from pipeline import fixtures, model

    structures = catalog.load(write_surface(tmp_path, "sheet"))
    instances = [model.Instance(i, s, cell, side) for s in structures for i, cell, side in s.instances]
    assert fixtures.highlight_cells(instances, {"structures": ["deep_r"]}, "normal") == [128, 384]
    assert fixtures.highlight_cells(instances, {"structures": ["deep_r"]}, "xray") == [128]
    assert fixtures.highlight_cells(instances, {"groups": ["g"]}, "isolate") == [128, 129, 384, 385, 386]


def test_no_cell_that_earlier_releases_used_is_taken_again_apps_would_colour_the_wrong_part():
    given_up = {334, 335, 338, 339, 358, 359, *range(398, 402), *range(481, 485)}
    structures = {cell for s in catalog.load() for _, cell, _ in s.instances}
    entries = tables.read(CATALOG / "patches.yaml")["patches"]
    patches = {covering["cell"] + left for entry in entries for covering in entry["covering"] for left in (0, 1)}
    assert not given_up & (structures | patches)
