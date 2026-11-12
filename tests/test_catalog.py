import pytest

from pipeline import catalog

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


def test_shipped_catalog_is_valid():
    structures = catalog.load()
    assert len({s.id for s in structures}) == len(structures) > 20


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
