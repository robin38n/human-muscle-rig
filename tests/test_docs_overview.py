"""The README stays true to the code. Its two Mermaid diagrams: every stage of `pipeline all` is a node of the
first, every label that is a path exists, and each block keeps to the plain subset (node and edge lines only). Its
counts are the model's, the pose it shows is a motion file the loader takes, and the pictures it shows are there."""

import ast
import json
import re

import pytest

from pipeline import motionfile
from pipeline.paths import DIST, ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")
BLOCKS = re.findall(r"```mermaid\n(.*?)```", README, re.S)
NODE = re.compile(r'(\w+)\["([^"]+)"\]')
EDGE = re.compile(r"(\w+) --> (\w+)")


def parse(block):
    """Labels by node id and the edges of one block; anything but the header, nodes and edges is an error."""
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    assert re.fullmatch(r"flowchart (LR|TD)", lines[0]), lines[0]
    nodes, edges = {}, []
    for line in lines[1:]:
        if node := NODE.fullmatch(line):
            assert node[1] not in nodes, f"node {node[1]} defined twice"
            nodes[node[1]] = node[2]
        elif edge := EDGE.fullmatch(line):
            edges.append((edge[1], edge[2]))
        else:
            pytest.fail(f"not a node or an edge line: {line}")
    return nodes, edges


def all_stages():
    """The modules `python -m pipeline all` runs: the imports of `_all` in __main__.py, without those that keep the
    stages' results (kept, stages, timing, trace)."""
    tree = ast.parse((ROOT / "pipeline" / "__main__.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_all":
            found = {a.name for sub in ast.walk(node) if isinstance(sub, ast.ImportFrom) for a in sub.names}
            return found - {"kept", "stages", "timing", "trace"}
    pytest.fail("no function _all in pipeline/__main__.py")


def test_there_are_two_diagrams():
    assert len(BLOCKS) == 2


@pytest.mark.parametrize("block", BLOCKS)
def test_a_block_is_nodes_and_edges_only(block):
    nodes, edges = parse(block)
    assert nodes and edges
    for a, b in edges:
        assert a in nodes and b in nodes, f"edge {a} --> {b} names a node that is not defined"
    linked = {x for edge in edges for x in edge}
    assert set(nodes) <= linked, f"nodes without an edge: {set(nodes) - linked}"
    for label in nodes.values():
        assert len(label.split()) <= 3, f"label of more than three words: {label}"


def test_every_stage_of_all_is_a_node_of_the_pipeline_diagram():
    nodes, _ = parse(BLOCKS[0])
    missing = all_stages() - set(nodes.values())
    assert not missing, f"stages of pipeline all missing from diagram 1: {sorted(missing)}"


@pytest.mark.parametrize("block", BLOCKS)
def test_every_path_label_exists(block):
    nodes, _ = parse(block)
    has_dist = (DIST / "human-muscle-rig.json").exists()
    release = f"{DIST.relative_to(ROOT).as_posix()}/"
    for label in nodes.values():
        if "/" in label or label.endswith((".pkl", ".npz", ".json")):
            if label.startswith(release) and not has_dist:
                continue
            assert list(ROOT.glob(label)), f"{label} is not in the checkout or after a build"


@pytest.mark.skipif(not (DIST / "human-muscle-rig.json").exists(), reason="build the model first")
def test_the_counts_named_are_the_models():
    meta = json.loads((DIST / "human-muscle-rig.json").read_text(encoding="utf-8"))
    for word in ("structures", "joints"):
        named = re.search(rf"(\d+) {word}", README)
        assert named, f"the README names no number of {word}"
        assert int(named[1]) == len(meta[word]), f"the README names {named[1]} {word}, the model has {len(meta[word])}"


def test_the_pose_shown_is_a_motion_file(tmp_path):
    blocks = re.findall(r"```json\n(.*?)```", README, re.S)
    assert len(blocks) == 1
    path = tmp_path / "readme.json"
    path.write_text(blocks[0], encoding="utf-8")
    assert "reach" in motionfile.load(path, strict=True)["poses"]


def test_the_pictures_shown_are_there():
    pictures = re.findall(r'<img src="([^"]+)"', README)
    assert pictures, "the README shows no picture"
    for picture in pictures:
        assert (ROOT / picture).is_file(), f"{picture} is not in the checkout"
