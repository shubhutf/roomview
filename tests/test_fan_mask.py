"""A ceiling must not be painted with the fan that hangs in front of it."""
from types import SimpleNamespace

import numpy as np

from roomview.mesh import _behind_fans, _label_faces

K = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])


def looking_up(x):
    """A camera on the floor at (x, 0, 0) that looks straight up."""
    c2r = np.eye(4)
    c2r[:3, :3] = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    c2r[0, 3] = x
    return c2r


def test_the_frame_with_the_fan_in_front_is_not_used():
    c2r = np.stack([looking_up(0.0), looking_up(0.8)])
    fan = [dict(P=np.random.default_rng(0).uniform([-0.1, 2, -0.1], [0.1, 2, 0.1], (400, 3)))]
    same = lambda P, i: P
    veil = _behind_fans(fan, c2r, np.stack([K, K]), (100, 100), same, 3.0)
    assert veil[0][50, 50] and not veil[0][5, 5]

    # A bit of ceiling right above the fan as the first camera sees it.
    verts = np.array([[-0.05, 3, -0.05], [0.05, 3, -0.05], [0, 3, 0.05]])
    faces = np.array([[0, 1, 2]])
    rec = SimpleNamespace(depth=np.full((2, 100, 100), 3.0), K=np.stack([K, K]))
    sharp = np.ones(2)
    assert _label_faces(verts, faces, rec, c2r, sharp, same)[0][0] == 0
    label, hidden = _label_faces(verts, faces, rec, c2r, sharp, same, veil=veil)
    assert label[0] == 1 and not hidden[0]

    # With only the first camera there is no other choice, and we are told so.
    one = SimpleNamespace(depth=rec.depth[:1], K=rec.K[:1])
    label, hidden = _label_faces(verts, faces, one, c2r[:1], sharp[:1], same, veil=veil[:1])
    assert label[0] == 0 and hidden[0]


def test_a_photo_from_outside_the_door_does_not_paint_the_door_wall():
    c2r = np.stack([np.eye(4), np.eye(4)])
    c2r[0, 2, 3], c2r[1, 2, 3] = -2.5, 1.0               # the door wall is at z = -2
    c2r[1, :3, :3] = np.diag([-1, 1, -1])                # the second looks at it from inside
    verts = np.array([[-0.05, 0, -2.01], [0.05, 0, -2.01], [0, 0.05, -2.01]])
    rec = SimpleNamespace(depth=np.full((2, 100, 100), 4.0), K=np.stack([K, K]))
    args = verts, np.array([[0, 1, 2]]), rec, c2r, np.ones(2), lambda P, i: P
    assert _label_faces(*args, see_through=True)[0][0] == 0         # it is the nearest
    assert _label_faces(*args, see_through=True, half=(2, 2))[0][0] == 1
