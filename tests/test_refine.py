import dataclasses

import cv2
import numpy as np

from tests import synthetic
from roomview.layout import find_layout
from roomview.refine import _slide_home, refine
from roomview.settle import _ceiling_edges

TRUE = np.array([synthetic.WIDTH, synthetic.HEIGHT, synthetic.DEPTH])


def _paint(rec, scale=4):
    """Give every surface a pattern fixed in the room; one wall stays blank."""
    paint = np.random.default_rng(1).integers(40, 230, 100_003)
    out = []
    for i in range(len(rec.depth)):
        d = cv2.resize(rec.depth[i], None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        h, w = d.shape
        K = rec.K[i]
        u, v = np.meshgrid((np.arange(w) + 0.5) / scale, (np.arange(h) + 0.5) / scale)
        cam = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
        P = cam @ rec.c2w[i, :3, :3].T + rec.c2w[i, :3, 3]
        img = np.zeros((h, w))
        for cell in (0.23, 0.09):
            q = np.floor(P / cell + 1e-3).astype(np.int64)
            img += paint[(q @ np.array([73856093, 19349663, 83492791])) % len(paint)] / 2
        img[P[..., 2] > synthetic.DEPTH / 2 - 0.02] = 190           # the blank door wall
        out.append(np.repeat(img.astype(np.uint8)[..., None], 3, -1))
    return out


def _painted_room():
    good = synthetic.make_room(n=20)
    # Undo the arbitrary world so the pattern can be painted in room coordinates.
    a = 0.7
    turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    c2w = good.c2w.copy()
    c2w[:, :3, 3] = (c2w[:, :3, 3] - [3, -1, 2]) @ turn
    c2w[:, :3, :3] = turn.T @ c2w[:, :3, :3]
    good = dataclasses.replace(good, c2w=c2w)
    good.images = _paint(good)
    return good


def test_a_photo_that_is_metres_and_70_degrees_off_is_placed_again():
    good = _painted_room()
    bad, depth = good.c2w.copy(), good.depth.copy()
    bad[9, :3, :3] = bad[9, :3, :3] @ cv2.Rodrigues(np.array([0, 0, np.radians(70)]))[0]
    bad[9, :3, 3] += [0.9, 0.7, 0.4]
    depth[9] *= 0.7                                      # and it thinks everything is close
    fixed, stretch, report = refine(dataclasses.replace(good, c2w=bad, depth=depth))
    assert report["placed_again"] == 1
    move = lambda T, i: np.linalg.inv(T[0]) @ T[i]       # compared with the first camera
    a, b = move(fixed.c2w, 9), move(good.c2w, 9)
    assert np.linalg.norm(a[:3, 3] - b[:3, 3]) < 0.05
    assert np.degrees(np.linalg.norm(cv2.Rodrigues(a[:3, :3].T @ b[:3, :3])[0])) < 1
    assert abs(np.exp(stretch[9]) * 0.7 - 1) < 0.03


def test_misplaced_cameras_are_brought_together():
    good = _painted_room()
    c2w = good.c2w
    rng = np.random.default_rng(3)
    bad, stretch = c2w.copy(), np.exp(0.03 * rng.standard_normal(20))
    for i in range(1, 20):
        bad[i, :3, :3] = cv2.Rodrigues(rng.standard_normal(3) * 0.04)[0] @ bad[i, :3, :3]
        bad[i, :3, 3] += rng.standard_normal(3) * 0.06
    bad[10, :3, 3] += [1.3, 0, 0.8]                     # one camera is metres away from the rest
    K = good.K.copy()                                   # and a lens guess that is off both ways
    K[:, 0, 0] *= 0.92
    K[:, 1, 1] *= 1.12
    shaken = dataclasses.replace(good, c2w=bad, depth=good.depth * stretch[:, None, None], K=K)

    fixed, _, report = refine(shaken)
    assert report["after_px"] < 1.5 < report["before_px"]
    assert np.allclose(fixed.K[:, 0, 0], fixed.K[:, 1, 1])
    assert abs(fixed.K[0, 0, 0] / good.K[0, 0, 0] - 1) < 0.01       # the true zoom is found
    size = find_layout(fixed).size
    ratio = size / TRUE
    assert np.abs(ratio / ratio.mean() - 1).max() < 0.01            # right shape
    assert abs(ratio.mean() - 1) < 0.03                             # size barely drifts
    turns = [np.degrees(np.linalg.norm(cv2.Rodrigues(
        (fixed.c2w[0, :3, :3].T @ fixed.c2w[i, :3, :3]).T
        @ (c2w[0, :3, :3].T @ c2w[i, :3, :3]))[0])) for i in range(20)]
    assert np.median(turns) < 0.5
    steps = np.linalg.norm(np.diff(fixed.c2w[:, :3, 3], axis=0), axis=1)
    true = np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1)
    assert np.abs(steps - true).max() < 0.15                        # and it is back in line


def test_a_video_without_detail_is_left_alone():
    rec = synthetic.make_room(n=8)
    rec.images = [np.full_like(im, 200) for im in rec.images]
    out, stretch, _ = refine(rec)
    assert np.array_equal(out.c2w, rec.c2w) and np.array_equal(out.depth, rec.depth)
    assert not stretch.any()


def test_a_loose_group_slides_back_along_the_ceiling():
    good = _painted_room()
    lay = find_layout(good)
    edges = _ceiling_edges(good, lay)
    loose = [i for i in edges if i + 1 in edges][:1]
    loose += [loose[0] + 1]                              # two photos that follow each other
    away = lay.R.T @ [0.6, 0, 0.3]
    bad = good.c2w.copy()
    bad[loose, :3, 3] += away
    group = np.full(20, next(i for i in range(20) if i not in loose))
    group[loose] = loose[0]
    found = _slide_home(dataclasses.replace(good, c2w=bad), None, group)
    assert sorted(found) == loose
    for i in loose:
        assert np.linalg.norm(found[i][0][:3, 3] - good.c2w[i, :3, 3]) < 0.1
    # Photos that are where they belong are not touched.
    assert _slide_home(good, None, group) == {}
