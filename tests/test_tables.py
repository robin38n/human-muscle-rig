"""The YAML tables as the pipeline reads them (pipeline/tables.py)."""

import os

import pytest
import yaml

from pipeline import tables
from pipeline.paths import CATALOG, RIG


@pytest.mark.parametrize("path", sorted([*CATALOG.glob("*.yaml"), *RIG.glob("**/*.yaml")]), ids=lambda path: path.name)
def test_every_table_reads_as_yamls_own_reader_gives_it(path):
    expected = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert repr(tables.read(path)) == repr(expected)  # the same types and the same order, not only equal


def test_who_reads_a_table_may_change_it_and_a_table_that_changed_is_read_anew(tmp_path, monkeypatch):
    path, read = tmp_path / "a.yaml", []
    load = yaml.load
    monkeypatch.setattr(yaml, "load", lambda *args: read.append(1) or load(*args))
    path.write_text("a: {b: [1, 2]}\n")
    tables.read(path)["a"]["b"].append(3)
    assert tables.read(path) == {"a": {"b": [1, 2]}} and len(read) == 1
    path.write_text("a: {b: [1, 2, 3]}\n")
    os.utime(path, ns=(1, 1))
    assert tables.read(path) == {"a": {"b": [1, 2, 3]}} and len(read) == 2
