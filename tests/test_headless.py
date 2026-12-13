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
                 lambda: s.export('a.png')):
        with pytest.raises(ValueError, match='open an image first'):
            call()
