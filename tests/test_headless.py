"""Run: .venv/bin/python -m pytest tests/test_headless.py. A Session on a copy of an image, the optimiser off."""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from dizher.headless import Session

IMAGE = Path(__file__).parent / 'images' / 'sunset.png'
FAST = {'optimise': {'enabled': False}}


@pytest.fixture
def image(tmp_path):
    shutil.copy(IMAGE, tmp_path / 'sunset.png')
    return tmp_path / 'sunset.png'


@pytest.fixture
def session(image):
    s = Session()
    s.open(image)
    s.set_params(FAST)
    return s


def test_describe(session, image):
    d = session.describe()
    json.dumps(d)
    assert d['mode']['cells'] == [24, 32] and d['mode']['size'] == [192, 256] and len(d['palette']) == 16
    assert d['project'] == str(image.resolve().with_suffix('')) and not d['saved'] and d['painted'] == 0
    coherence = d['nodes']['select']['params']['coherence']
    assert (coherence['min'], coherence['max']) == (0.0, 8.0) and 'default' in coherence
    assert d['nodes']['select']['label'] == 'Select pairs' and 'overpaint' not in d['nodes']
    assert d['nodes']['optimise']['params']['enabled']['value'] is False


def test_set_params(session):
    assert session.set_params({'select': {'coherence': 2}, 'target': {'colours': [0, 1, 2, 7]}}) == {
        'select': {'coherence': 2.0}, 'target': {'colours': [0, 1, 2, 7]}}
    assert session.graph['target'].params.colours == (0, 1, 2, 7)
    before = session.graph
    for bad in ({'nope': {}}, {'overpaint': {'overrides': []}}, {'select': {'nope': 1}},
                {'select': {'coherence': 'x'}}, {'select': {'coherence': 99}}, {'halftoner': {'halftoner': 'Dots'}},
                {'select': {'coherence': 1}, 'eye': {'luma_scale': 0}}, {'target': {'colours': [99]}}):
        with pytest.raises(ValueError):
            session.set_params(bad)
        assert session.graph is before


def test_render_views(session):
    for view in ('result', 'seen', 'source', 'pairs', 'error'):
        out = session.render(view, 'halftone', 2)
        assert out.shape == (384, 512, 3) and out.dtype == np.uint8
    assert session.render('result', 'halftone', 1).shape == (192, 256, 3)
    assert session.render('result', 'halftone', 2, region=(2, 3, 4, 5)).shape == (64, 80, 3)
    gridded = session.render('result', 'halftone', 2, grid=True)
    assert gridded.shape[0] > 384 and gridded.shape[1] > 512
    for bad in (dict(view='x'), dict(stage='x'), dict(region=(0, 0, 25, 1)), dict(region=(0, 0, 0, 1)), dict(scale=0),
                dict(scale=9)):
        with pytest.raises(ValueError):
            session.render(**{'stage': 'halftone', **bad})
    assert session.render('result', 'halftone', 8, region=(0, 0, 4, 32)).shape == (256, 2048, 3)


def test_seen_is_smoother(session):
    result, seen = (session.render(v, 'halftone', 3).astype(float) for v in ('result', 'seen'))
    assert np.abs(result - seen).mean() > 1
    assert np.abs(np.diff(seen, axis=1)).mean() < np.abs(np.diff(result, axis=1)).mean()


def test_paint_and_cells(session):
    auto = session.cells()
    assert auto.shape == (24, 32, 2)
    assert session.paint([(1, 2, 2, 5), (0, 0, -1, 7)]) == 2
    assert tuple(session.cells((1, 2, 1, 1))[0, 0]) == (2, 5) and 7 in session.cells((0, 0, 1, 1))[0, 0]
    assert session.describe()['painted'] == 2
    assert session.paint([(1, 2, 3, 4)]) == 2 and tuple(session.cells((1, 2, 1, 1))[0, 0]) == (3, 4)
    assert session.paint([(1, 2, -1, -1)]) == 1 and session.graph['overpaint'].params.overrides == ((0, 0, -1, 7),)
    for bad in ([(24, 0, 1, 1)], [(0, 32, 1, 1)], [(0, 0, 16, 1)], [(0, 0, -2, 1)], [(5, 5, 1, 1), (0, 0, 99, 1)]):
        with pytest.raises(ValueError):
            session.paint(bad)
        assert session.graph['overpaint'].params.overrides == ((0, 0, -1, 7),)
    assert session.paint([], clear=True) == 0 and (session.cells() == auto).all()
    assert session.render('pairs', 'halftone', 1).shape == (192, 256, 3)


def test_pixels_follow_displayed_ink_and_paper(session):
    session.paint([[1, 2, 15, 8]])   # darker ink: the converter stores this pair in reverse
    before = session.render(scale=1)
    assert session.paint_pixels([[16, 8, 1], [17, 8, 1], [17, 8, 0]]) == 2
    expected = before.copy()
    expected[8, 16:18] = [[0, 0, 0], [255, 255, 255]]
    np.testing.assert_array_equal(session.render(stage='halftone', scale=1), expected)
    session.paint([[1, 2, 8, 10]])
    assert session.render(scale=1)[8, 16:18].tolist() == [[255, 0, 0], [0, 0, 0]]
    assert session.paint_pixels([[16, 8, -1]]) == 1
    assert session.paint_pixels([], clear=True) == 0
    assert session.describe()['painted'] == 1
    session.paint([[1, 2, 15, 8]])
    np.testing.assert_array_equal(session.render(scale=1), before)


def test_pattern_tiles_across_pairs_with_a_mask(session):
    session.paint([[0, 0, 0, 7], [0, 1, 8, 14]])
    assert session.paint_pattern(6, 3, ['0'], width=5, height=2) == 10
    assert session.paint_pattern(6, 3, ['1.', '01'], mask=['11101', '10111']) == 10
    black, grey, yellow = [0, 0, 0], [205] * 3, [255, 255, 0]
    assert session.render(scale=1)[3:5, 6:11].tolist() == [
        [grey, black, yellow, black, yellow], [black, black, black, yellow, black]]
    assert session.paint_pattern(6, 3, ['.-', '--']) == 7
    assert session.describe()['painted_pixels'] == 7


def test_lock_survives_reconversion_and_reopen(session, image):
    from dizher.ui.app import unpainted
    session.paint([[0, 1, 15, 8]])
    session.paint_pixels([[8, 0, 1], [9, 0, 0]])
    before, pairs = session.render(scale=1), session.cells()
    assert session.lock_cells(region=[0, 0, 1, 2], stage='halftone') == 2
    assert session.lock_cells([[0, 1], [0, 1]]) == 2
    cv2.imwrite(str(image), 255 - cv2.imread(str(image)))
    session.set_params({'halftone': {'dithering': 0.0}, 'framing': {'shift_x': 20}})
    folder = session.save()
    again = Session()
    again.open(folder)
    assert again.graph == session.graph and again.describe()['locked'] == 2
    assert again.locked_cells == {(0, 0), (0, 1)}
    now = again.render(scale=1)
    np.testing.assert_array_equal(now[:8, :16], before[:8, :16])
    np.testing.assert_array_equal(again.cells([0, 0, 1, 2]), pairs[:1, :2])
    assert (now[8:] != before[8:]).any()
    hidden = unpainted(again.graph)['overpaint'].params
    assert not (hidden.overrides or hidden.pixels or hidden.locks)
    assert again.lock_cells([[0, 0]], locked=False) == 1
    assert again.lock_cells(region=[0, 0, 1, 2], locked=False) == 0
    released = again.render(scale=1)
    assert (released[:8, :16] != before[:8, :16]).any()
    assert released[0, 8:10].tolist() == [[0, 0, 0], [255, 255, 255]]
    assert again.paint_pixels([[8, 0, -1]]) == 1


def test_painting_errors_are_atomic(session):
    session.paint_pixels([[15, 3, 0]])
    session.lock_cells([[0, 1]])
    before = session.graph
    for call in (
        lambda: session.paint_pixels([[0, 0, 1], [256, 0, 0]], clear=True),
        lambda: session.paint_pixels([[1, 1, 2]]),
        lambda: session.paint_pixels([[-1, 1, 0]]),
        lambda: session.paint_pixels([[0, 0, 0], [15, 3, -1]]),
        lambda: session.paint([[0, 0, 2, 3], [0, 1, 0, 7]]),
        lambda: session.paint_pattern(7, 0, ['11']),
        lambda: session.paint_pattern(0, 0, ['01', '0']),
        lambda: session.paint_pattern(0, 0, ['x']),
        lambda: session.paint_pattern(0, 0, [], mask=[]),
        lambda: session.paint_pattern(0, 0, ['1'], mask=['1'], width=2),
        lambda: session.paint_pattern(0, 0, ['1'], mask=['.']),
        lambda: session.paint_pattern(0, 0, ['1'], height=0),
        lambda: session.paint_pattern(255, 191, ['..']),
        lambda: session.lock_cells([[0, 1], [24, 0]], locked=False),
        lambda: session.lock_cells([[0, 0]], region=[0, 0, 1, 1]),
        lambda: session.lock_cells(region=[0, 0, 1, 33]),
        lambda: session.lock_cells([[0, 0]], stage='bad'),
    ):
        with pytest.raises(ValueError):
            call()
        assert session.graph is before
    assert session.paint_pattern(7, 0, ['11'], mask=['10']) == 2


def test_clear_keeps_the_strokes_under_locks(session):
    session.paint([[0, 0, 0, 7], [0, 1, 15, 8]])
    session.paint_pixels([[7, 0, 0], [8, 0, 1], [15, 7, 0]])
    session.lock_cells([[0, 1]])
    assert session.paint([], clear=True) == 1
    assert session.paint_pixels([], clear=True) == 2
    session.lock_cells([[0, 1]], locked=False)
    assert tuple(session.cells()[0, 1]) == (15, 8)
    assert session.render(scale=1)[[0, 7], [8, 15]].tolist() == [[0, 0, 0], [255, 255, 255]]


def test_manual_dots_survive_dbs(session):
    session.paint([[0, 0, 8, 15], [0, 1, 8, 15]])
    session.lock_cells([[0, 0]], stage='halftone')
    session.paint_pattern(8, 0, ['110', '001'], width=8, height=8)
    before = session.render(scale=1)
    session.set_params({'optimise': {'enabled': True, 'structure': 0.0}, 'halftone': {'checker': True},
                        'light': {'exposure': -3.0}})
    np.testing.assert_array_equal(session.render(scale=1)[:8, :16], before[:8, :16])


def test_c64_bottom_right_cell(session):
    session.set_params({'target': {'mode': 'C64 hires', 'colours': [0, 1]}})
    session.paint([[24, 39, 1, 0]])
    session.paint_pattern(318, 199, ['10'])
    session.lock_cells([[24, 39]])
    assert session.render(scale=1)[199, 318:].tolist() == [[0, 0, 0], [255, 255, 255]]


def test_save_and_reopen(session, image):
    session.paint([(1, 2, 2, 5)])
    folder = session.save()
    assert folder == image.resolve().with_suffix('') and (folder / 'project.json').is_file()
    assert session.describe()['saved']
    session.save()
    for path in (image, folder):
        again = Session()
        again.open(path)
        assert again.graph == session.graph and again.folder == folder
    with pytest.raises(FileNotFoundError):
        Session().open(image.with_name('missing.png'))


def test_export(session):
    path = session.export('out.scr')
    assert path == session.folder / 'build' / 'out.scr' and path.stat().st_size == 6912
    assert session.export(session.folder.parent / 'out.png').is_file()


def test_source_edit_is_picked_up(session, image):
    first = session.render('result', 'halftone', 1)
    cv2.imwrite(str(image), 255 - cv2.imread(str(image)))
    assert (session.render('result', 'halftone', 1) != first).any()


def test_needs_open():
    s = Session()
    for call in (s.describe, s.cells, s.render, s.save, lambda: s.set_params({}), lambda: s.paint([]),
                 lambda: s.paint_pixels([]), lambda: s.paint_pattern(0, 0, ['1']), lambda: s.lock_cells([[0, 0]]),
                 lambda: s.export('a.png')):
        with pytest.raises(ValueError, match='open an image first'):
            call()
