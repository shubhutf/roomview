"""Ceiling fans must survive the surface building."""
import numpy as np

from roomview.mesh import _fans, _narrow, _sheets

F, W, H = 250.0, 280, 360                     # a camera on its back, looking straight up
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
UP = np.eye(4)
UP[:3, :3] = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])     # camera z is up in the room
UP[:3, 3] = [0, 1.2, 0]


def _fan(tilt=0.0):
    """Ceiling 1.8 m above the camera, three blades 0.4 m below it."""
    v, u = np.mgrid[:H, :W]
    x, y = (u + 0.5 - W / 2) / F * 1.4, (v + 0.5 - H / 2) / F * 1.4
    fan = np.hypot(x, y) < 0.1
    for a in np.radians([90, 210, 330]):
        along, across = x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a)
        fan |= (along > 0) & (along < 0.6) & (np.abs(across) < 0.06)
    return np.where(fan, 1.4 + tilt * x, 1.8), fan


def test_fan_blades_are_found_and_a_big_box_is_not():
    depth, fan = _fan()
    found = _narrow(depth, F)
    assert (found & fan).sum() > 0.95 * fan.sum()
    assert (found & ~fan).sum() < 0.05 * fan.sum()
    box = np.full((H, W), 3.0)
    box[100:260, 60:220] = 2.0                # a wardrobe, over 1 m wide
    assert not _narrow(box, F).any()


def test_a_tilted_fan_is_levelled_and_kept_whole():
    depth, fan = _fan(tilt=0.25)
    c2r = np.stack([UP, UP])
    found = _fans(np.stack([depth, depth]), np.stack([K, K]), c2r, 3.0)
    assert [p["i"] for p in found] == [0, 1]
    V, faces, label = _sheets(found, depth.shape)
    assert np.ptp(V[:, 1]) < 1e-6 and abs(V[0, 1] - 2.6) < 0.05
    assert abs(len(V) - fan.sum()) < 0.05 * fan.sum()       # the second frame adds nothing new
    assert set(label) == {0} and len(faces) > 1.5 * fan.sum()


def test_narrow_things_that_are_not_fans_are_left_alone():
    depth, _ = _fan()
    assert _fans(depth[None], K[None], UP[None], 6.0) == []          # too low: a table, say
