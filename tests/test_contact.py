from PIL import Image

from pipeline import contact


def _png(path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (40, 60), color).save(path)


def _sources(tmp_path):
    return tuple((title, tmp_path / name) for title, name in (("A", "a"), ("B", "b"), ("C", "c")))


def _cell(sheet, column, row):
    return sheet.getpixel((column * 20 + 10, contact.LABEL + row * (30 + contact.LABEL) + contact.LABEL + 15))


def test_rows_come_from_each_source_folder_and_a_missing_render_stays_white(tmp_path):
    sources = _sources(tmp_path)
    for (_, folder), color in zip(sources, ((255, 0, 0), (0, 255, 0), (0, 0, 255))):
        _png(folder / "shot_1.png", color)
        if folder.name != "c":
            _png(folder / "shot_2.png", color)
    out = tmp_path / "out"
    files = contact.write_sheets(sources, ["shot_1", "shot_2"], out)
    assert [f.name for f in files] == ["contact_01.png"]
    sheet = Image.open(files[0])
    assert sheet.size == (60, (30 + contact.LABEL) * 2 + contact.LABEL)
    assert [_cell(sheet, c, 0) for c in range(3)] == [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    assert [_cell(sheet, c, 1) for c in range(3)] == [(255, 0, 0), (0, 255, 0), (255, 255, 255)]
    top = contact.LABEL + (30 + contact.LABEL) + contact.LABEL
    missing = sheet.crop((40, top, 60, top + 30))
    assert any(p[0] > 150 and p[1] < 100 for _, p in missing.getcolors())


def test_more_shots_than_a_sheet_holds_go_on_in_the_next(tmp_path):
    sources, names = _sources(tmp_path), [f"shot_{n}" for n in range(contact.ROWS_PER_SHEET + 1)]
    for _, folder in sources:
        for n, name in enumerate(names):
            _png(folder / f"{name}.png", (10 * n, 10, 10))
    files = contact.write_sheets(sources, names, tmp_path / "out")
    assert [f.name for f in files] == ["contact_01.png", "contact_02.png"]
    assert [_cell(Image.open(files[1]), c, 0) for c in range(3)] == [(10 * contact.ROWS_PER_SHEET, 10, 10)] * 3


def test_the_pictures_before_a_change_stand_beside_the_new_ones_and_no_column_is_empty(tmp_path, monkeypatch):
    sources = _sources(tmp_path)
    monkeypatch.setattr(contact, "BEFORE", ("before", tmp_path / "before"))
    _png(sources[1][1] / "shot.png", (1, 2, 3))
    assert contact.there(sources) == [sources[1]]
    _png(tmp_path / "before" / "shot.png", (4, 5, 6))
    assert contact.there(sources) == [sources[1], contact.BEFORE]


def test_stale_sheets_of_an_earlier_run_are_removed(tmp_path):
    sources = _sources(tmp_path)
    for _, folder in sources:
        _png(folder / "shot.png", (1, 2, 3))
    out = tmp_path / "out"
    out.mkdir()
    for n in (1, 2, 7):
        _png(out / f"contact_{n:02d}.png", (9, 9, 9))
    (out / "notes.txt").write_text("keep")
    contact.write_sheets(sources, ["shot"], out)
    assert sorted(p.name for p in out.iterdir()) == ["contact_01.png", "notes.txt"]
    assert Image.open(out / "contact_01.png").getpixel((10, contact.LABEL * 2 + 15)) == (1, 2, 3)
