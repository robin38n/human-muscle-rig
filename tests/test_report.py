"""`pipeline report` (report.py, ADR 4.6): what fails, what moved and which pictures changed, against an earlier run or
the record."""

import json

import numpy as np
import pytest
from PIL import Image

from pipeline import bake, record, report, verify
from pipeline.paths import BODIES


@pytest.fixture
def built(monkeypatch, tmp_path):
    """Both bodies as a run leaves them: `put(body, part, checks, values, pictures)` writes what one finds."""

    def build_of(name):
        return tmp_path / "build" / ("" if name == BODIES[0] else name)

    monkeypatch.setattr(report, "build_of", build_of)
    monkeypatch.setattr(report, "dist_of", lambda name: tmp_path / "dist" / name)
    monkeypatch.setattr(report, "OUT", tmp_path / "build" / "report")
    monkeypatch.setattr(report, "BEFORE", tmp_path / "build" / "before")
    monkeypatch.setattr(record, "files_of", lambda name: (None, tmp_path / f"record.{name}.json"))

    def put(name, part="the examples", failing=(), values=None, tests=(), commit="a" * 40):
        folder = build_of(name) / report._parts(name)[part][0]
        folder.mkdir(parents=True, exist_ok=True)
        names = dict.fromkeys(m.check for m in report.MEASURES.values()) | {"stance, lite": 0, **dict(failing)}
        found = [{"name": n, "ok": n not in dict(failing), "detail": dict(failing).get(n, "fine")} for n in names]
        (folder / "report.json").write_text(json.dumps(found))
        (folder / "values.json").write_text(json.dumps({"examples": values or VALUES}))
        (build_of(name) / "tests").mkdir(exist_ok=True)
        cases = "".join(
            f'<testcase classname="tests.test_{t}" name="it"><failure message="off&#10;more"/></testcase>'
            for t in tests
        )
        (build_of(name) / "tests" / "all.xml").write_text(f"<testsuites><testsuite>{cases}</testsuite></testsuites>")
        (tmp_path / "dist" / name).mkdir(parents=True, exist_ok=True)
        (tmp_path / "dist" / name / "rig.build.json").write_text(json.dumps({"commit": commit}))

    def put_all(**kinds):
        for name in BODIES:
            for part in report._parts(name):
                put(name, part, **kinds)

    put.all, put.build_of = put_all, build_of
    return put


VALUES = {
    "pose stand": {"full": {"off": 0.001, "flipped": 0.005, "balance": 0.05}, "lite": {"off": 0.001}},
    "clip hop": {"full": {"off": 0.002, "flipped": 0.004, "balance": 0.04}, "lite": {"off": 0.002}},
}


def changed(example, **measures):
    """VALUES with some of the full model's replaced, on the lighter one as well where it has them."""
    out = json.loads(json.dumps(VALUES))
    for by in out[example].values():
        by |= {k: v for k, v in measures.items() if k in by}
    return out


def told(bodies=BODIES):
    """(the report, whether it fails)."""
    lines = []
    try:
        report.run(bodies, log=lines.append)
    except SystemExit as end:
        assert end.code == 1
        return lines[0], True
    return lines[0], False


def test_every_value_of_the_record_and_every_check_of_a_run_has_its_words():
    assert set(report.MEASURES) == set(record.NOISE)
    names = {c if isinstance(c, str) else c.name for c in verify.RUN} | set(bake.CHECKED)
    assert {name.split(",")[0] for name in names} == set(report.SAYS)
    assert {m.check for m in report.MEASURES.values()} <= names and set(report.READINGS) <= names


@pytest.mark.parametrize("name", BODIES)
def test_no_value_recorded_lies_past_the_limit_told_for_it(name):
    # the checks passed when it was recorded: a limit told wrong shows here
    examples = json.loads(record.files_of(name)[1].read_text())["examples"]
    assert report.past(examples) == {}


def test_limits_are_told_the_way_they_bind():
    assert report._allowed("full", "balance") == "at least 10.0 mm"
    assert (
        report._allowed("full", "balance_held") == "at most 75.0 mm"
        and report.shown("balance_held", -0.06) == "60.0 mm"
    )
    assert report._allowed("full", "volume_low") == "at least 0.30 x"
    assert report._allowed("full", "stretch_step") == ""


def test_keeping_where_nothing_was_built_leaves_a_folder_for_the_log_of_the_next_run(built):
    report.keep(BODIES)
    assert all(built.build_of(name).is_dir() for name in BODIES)


def test_the_same_values_break_nothing_and_move_nothing(built):
    built.all()
    report.keep(BODIES)
    built.all(commit="b" * 40)
    text, fails = told()
    assert not fails and "**Nothing breaks.** Compared with the model at aaaaaaaa." in text
    assert "No example and no move measures differently" in text and "|" not in text


def test_a_value_past_its_limit_names_body_example_measure_and_limit_and_the_command_that_asks_again(built):
    built.all()
    report.keep(BODIES)
    built.all()
    built(
        "female",
        failing={"stance": "clip hop frame 3: off 7.0 mm (limit 5.0 mm)"},
        values=changed("clip hop", off=0.007),
    )
    text, fails = told()
    assert fails and "1 value past what is allowed" in text
    assert "| woman | a flat foot off the floor | clip hop | 7.0 mm | at most 5.0 mm |" in text
    assert "- woman, the examples, “stance”: clip hop frame 3" in text
    assert 'uv run python -m pipeline verify --only "stance" --body female' in text
    assert "Worse than before" not in text  # told once


def test_a_check_that_no_value_explains_is_told_in_words(built):
    built.all()
    report.keep(BODIES)
    built.all()
    built("male", "the moves of motion/", failing={"range of motion": "pose far: past its end"})
    text, fails = told()
    assert fails and "| man | does not hold: no pose goes past what a body can take |" in text
    assert "uv run python -m pipeline motion motion\n" in text


def test_what_fails_without_the_change_too_is_named_and_does_not_fail_the_report(built):
    off = {"failing": {"stance": "clip hop: off"}, "values": changed("clip hop", off=0.007), "tests": ["old"]}
    built.all(**off)
    report.keep(BODIES)
    built.all(**off)
    text, fails = told()
    assert not fails and "Fails without this change too" in text and "tests/test_old.py::it" in text
    both = changed("clip hop", off=0.007)
    both["pose stand"]["full"]["off"] = 0.006  # another example past the same limit is the change's
    built.all(**{**off, "values": both, "tests": ["old", "new"]})
    text, fails = told()
    assert fails and "a flat foot off the floor | pose stand | 6.0 mm" in text
    assert "- `tests/test_new.py::it`: off" in text.split("Fails without this change too")[0]
    built.all(**{**off, "values": changed("clip hop", off=0.0078)})  # past it before, and further by now
    text, fails = told()
    assert fails and "a flat foot off the floor | clip hop | 7.8 mm" in text


def test_what_moved_beyond_the_noise_is_told_worst_first_with_its_limit(built):
    built.all()
    report.keep(BODIES)
    noise = record.NOISE
    built.all()
    built("male", values={
        **changed("clip hop", flipped=0.004 + noise["flipped"] / 2, balance=0.025),
        **{"pose stand": changed("pose stand", flipped=0.015, balance=0.06)["pose stand"]},
    })  # fmt: skip
    text, fails = told()
    assert not fails and "**Nothing breaks.** Some of it measures worse than before" in text
    worse, better = text.split("### Worse than before")[1].split("### Better than before")
    rows = [line.split(" | ")[1:] for line in worse.splitlines() if line.startswith("| man")]
    assert rows == [  # by the share it takes of the room there was: 10 of 15, 15 of 30
        ["surface folded over", "pose stand", "0.5 %", "1.5 %", "at most 2 % |"],
        ["the centre of mass inside what carries the body", "clip hop", "40.0 mm", "25.0 mm", "at least 10.0 mm |"],
    ]
    assert "pose stand | 50.0 mm | 60.0 mm" in better


def test_a_measure_has_one_row_on_a_body_which_names_the_worst_first():
    def value(example, now, variant="full", body="male"):
        return report.Value(body, variant, "off", example, now, 0.0)

    found = [value(f"pose {k}", 0.006 + k / 1e4) for k in range(6)]
    found += [value("pose 5", 0.0065, "lite"), value("clip a", 0.007, "lite", "female")]
    assert [row for _, row in report.rows_of(found, report._over)] == [
        ("woman, lighter model", "a flat foot off the floor", "clip a", "7.0 mm", "at most 5.0 mm"),
        ("man", "a flat foot off the floor", "pose 5, pose 4, pose 3, pose 2 and 2 more", "6.5 mm", "at most 5.0 mm"),
    ]
    lines = report._table(("Body", "What", "Where"), [("man", f"what {k}", "a|b") for k in range(40)], 5)
    assert len(lines) == 8 and lines[-1] == "\n… and 35 more." and lines[2] == "| man | what 0 | a/b |"


def test_what_takes_little_of_the_room_to_its_limit_is_counted_and_not_shown(built):
    built.all()
    report.keep(BODIES)
    built.all()
    built("male", values=changed("pose stand", off=0.00115))  # 0.15 mm of the 4 there were, past the noise of 0.1
    text, fails = told()
    assert not fails and "### Worse than before\n\n1 by less than 5% of the room to the limit." in text


def test_readings_are_alike_but_for_a_hundredth_of_each_number():
    assert report._alike("glb_mb 1.956/2.1, 3 of 4", "glb_mb 1.955/2.1, 3 of 4")
    assert not report._alike("strays 0.845 mm", "strays 0.900 mm")
    assert not report._alike("roughest on sartorius_r (1.1 mm)", "roughest on gracilis_r (1.1 mm)")


def test_a_value_worse_than_its_record_says_what_to_do_and_is_no_test_of_the_code(built, monkeypatch):
    built.all()
    report.keep(BODIES)
    built.all()
    monkeypatch.setattr(
        report, "tests_of", lambda folder: {} if "before" in folder.parts else {f"{report.RECORDED}[female]": "worse"}
    )
    monkeypatch.setattr(record, "files_of", lambda name: (None, report.ROOT / "tests" / "data" / f"record.{name}.json"))
    text, fails = told(BODIES[1:])
    assert (
        fails and "**Something breaks: values worse than their record.**" in text and "### Tests that fail" not in text
    )
    assert "than recorded in `tests/data/record.female.json`" in text and "pipeline record --body female\n" in text


def test_a_test_that_fails_on_both_bodies_is_told_once_with_the_command_that_repeats_it(built):
    built.all()
    report.keep(BODIES)
    built.all(tests=("pose",))
    text, fails = told()
    assert fails and "**Something breaks: 1 failing test.**" in text
    assert text.count("- `tests/test_pose.py::it`: off\n") == 1 and "-m pipeline test tests/test_pose.py\n" in text


def test_the_test_of_the_record_is_there_by_the_name_the_report_knows():
    path, name = report.RECORDED.split("::")
    assert f"def {name}(" in (report.ROOT / path).read_text(encoding="utf-8")


def test_a_run_that_stopped_is_not_taken_for_the_one_before_it(built):
    built.all()
    report.keep(BODIES)
    for part in report._parts("male"):
        built("male", part)
    (built.build_of("female") / "all.log").write_text("a line\nValueError: no such joint\n")
    text, fails = told()
    assert fails and "**woman, the examples: the checks did not run to their end.**" in text
    assert "ValueError: no such joint" in text and "**woman: the tests did not run.**" in text
    assert not told(["male"])[1]


def test_without_an_earlier_run_the_examples_are_held_to_the_record(built, tmp_path):
    for name in BODIES:
        (tmp_path / f"record.{name}.json").write_text(json.dumps({"examples": changed("pose stand", off=0.0001)}))
    built.all()
    text, fails = told()
    assert not fails and "Compared with the record in tests/data/." in text
    assert "| man | a flat foot off the floor | pose stand | 0.1 mm | 1.0 mm | at most 5.0 mm |" in text


def test_pictures_that_changed_are_shown_before_beside_after(built):
    built.all()
    web = built.build_of("male") / "renders" / "web"
    web.mkdir(parents=True)
    grey = np.full((40, 30, 3), 128, np.uint8)
    for shot in ("front", "back", "noise"):
        Image.fromarray(grey).save(web / f"{shot}.png")
    (web / "front.key").write_text("key")
    report.keep(BODIES)
    assert sorted(p.name for p in (report.BEFORE / "male" / "web").iterdir()) == ["back.png", "front.png", "noise.png"]
    built.all()
    moved = grey.copy()
    moved[:10] = 200
    Image.fromarray(moved).save(web / "front.png")
    Image.fromarray(grey + 3).save(web / "noise.png")
    text, fails = told()
    assert not fails and "1 of 3 pictures changed" in text and "front (man) 25.0%" in text
    assert "pictures.html" not in text and "pictures.html" in "".join(
        report._pictured([(0.25, "man", "front")], 3, "1")
    )
    page = (report.OUT / "pictures.html").read_text(encoding="utf-8")
    assert page.count("<figure>") == 1 and page.count("data:image/jpeg;base64,") == 3
