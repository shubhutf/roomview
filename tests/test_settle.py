"""Photos slide a little on flat surfaces until they agree."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from roomview import settle
from roomview.settle import _agree, _slide, height_fix, move


def edges(img):
    g = cv2.GaussianBlur(img, (0, 0), 1.5)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return cv2.magnitude(gx, gy), np.ones(img.shape, np.uint8), gx, gy


def border(x, y):
    img = np.zeros((180, 180), np.float32)
    cv2.rectangle(img, (40 + x, 30 + y), (150 + x, 140 + y), 1, 3)
    cv2.circle(img, (100 + x, 80 + y), 12, 1, 2)
    return edges(img)


def test_a_shifted_ceiling_border_is_found():
    M = _slide(border(0, 0), border(9, -6), 22, 50)
    assert M @ [90, 90, 1] == pytest.approx([99, 84], abs=1)


def test_one_line_only_tells_the_shift_across_it():
    a, b = np.zeros((180, 180), np.float32), np.zeros((180, 180), np.float32)
    a[:, 60:63], b[:, 70:73] = 1, 1
    M = _slide(edges(a), edges(b), 22, 50)
    assert M is not None and (M @ [90, 90, 1])[0] == pytest.approx(100, abs=2)

    # A made-up 40 cm slide along the line must not move anything that way.
    x = np.linspace(0, 1, 20) * 1j
    turn, shift = _agree([(0, 1, x, x + 0.1 + 0.4j, np.ones(20, complex))], 2)
    assert shift[0].real - shift[1].real == pytest.approx(0.1, abs=0.02)
    assert abs(shift[0].imag - shift[1].imag) < 0.02


def test_wrong_pairs_lose_and_right_ones_meet():
    rng = np.random.default_rng(0)
    x = rng.random((4, 30)) * 3 + 1j * rng.random((4, 30)) * 3
    off = np.array([0, 0.2, 0.2, 0.05j])                 # where each photo wrongly puts things
    rows = [(i, j, x[i] + off[i], x[i] + off[j], None) for i in range(4) for j in range(i + 1, 4)]
    rows.append((0, 3, x[0], x[0] + 0.4 - 0.4j, None))   # a look-alike
    turn, shift = _agree(rows, 4)
    there = turn[:, None] * (x[0] + off[:, None]) + shift[:, None]
    assert np.abs(there - there[0]).max() < 0.03


def test_only_points_on_that_surface_move():
    size = np.array([4.0, 3.0, 5.0])
    P = np.array([[1.0, 3.0, 1.0], [1.0, 1.5, 1.0], [1.0, 0.0, 1.0]])
    out = move(P, {"ceiling": (1.0, 0.1 - 0.2j)}, size)
    assert out[0] == pytest.approx([0.9, 3.0, 1.2])
    assert (out[1:] == P[1:]).all() and P[0, 0] == 1.0


def test_a_ceiling_seen_too_high_is_measured_right(monkeypatch):
    """Cameras 1.5 m up under a 3 m ceiling that the depth network put at 3.15 m."""
    rng = np.random.default_rng(1)
    spots = rng.uniform(-2, 2, (6, 2))
    c2w = np.tile(np.eye(4), (6, 1, 1))
    c2w[:, [0, 2], 3], c2w[:, 1, 3] = spots, 1.5
    rec = SimpleNamespace(c2w=c2w)
    lay = SimpleNamespace(chosen={"ceiling": 0}, R=np.eye(3), size=np.array([4, 3.15, 4]),
                          offset=lambda side: 3.15)
    true = rng.uniform(-2, 2, (25, 2)) @ [1, 1j]
    seen = [s + (true - s) * 1.65 / 1.5 for s in spots @ [1, 1j]]    # pushed out from below
    rows = [(i, j, seen[i], seen[j], None) for i in range(6) for j in range(i + 1, 6)]
    monkeypatch.setattr(settle, "_by_detail", lambda *a: rows)
    monkeypatch.setattr(settle, "_by_lines", lambda *a: [])
    assert height_fix(rec, lay) * 3.15 == pytest.approx(3.0, abs=0.01)

    # Photos that disagree at random say nothing, so the height stays.
    odd = [(i, j, x, y + rng.normal(0, 0.4, 2) @ [1, 1j], d) for i, j, x, y, d in rows]
    monkeypatch.setattr(settle, "_by_detail", lambda *a: odd)
    assert height_fix(rec, lay) == 1.0
