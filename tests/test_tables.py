"""The YAML tables as the pipeline reads them (pipeline/tables.py)."""

import os

import yaml

from pipeline import tables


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
