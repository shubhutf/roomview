import cv2
import numpy as np
import pytest

from roomview import frames


class FakeVideo:
    """A phone video stored sideways: the top of the scene is a bright strip on the left."""

    def __init__(self, tag, n=40):
        self.tag, self.left = tag, n
        self.img = np.random.default_rng(0).integers(0, 60, (180, 320, 3), np.uint8)
        self.img[:, :40] = 255

    def isOpened(self): return True
    def set(self, *a): return True
    def release(self): pass
    def retrieve(self): return True, self.img

    def get(self, prop):
        return {cv2.CAP_PROP_ORIENTATION_META: self.tag, cv2.CAP_PROP_FPS: 8.0}.get(prop, 0)

    def grab(self):
        self.left -= 1
        return self.left >= 0


@pytest.mark.parametrize("tag,shape", [(0, (180, 320)), (90, (320, 180))])
def test_upright_phone_videos_are_turned(monkeypatch, tag, shape):
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: FakeVideo(tag))
    out = frames.extract_frames("x.mov", 4)
    assert out[0].image.shape[:2] == shape
    if tag == 90:
        assert out[0].image[:30].mean() > 200              # the bright strip is on top


def test_neighbouring_picks_always_overlap():
    rng = np.random.default_rng(1)
    motion = rng.gamma(0.6, 0.05, 700)                      # stops, slow parts and quick turns
    sharp = rng.uniform(50, 1000, 700)
    n = frames._enough(motion)
    path = np.cumsum(motion)
    keep = frames._choose(sharp, motion, n)
    step = path[-1] / n
    assert len(keep) == n
    assert np.diff(path[keep]).max() < 1.75 * step          # it was up to two steps before


def test_more_camera_motion_means_more_frames():
    assert frames._enough(np.full(100, 0.01)) == 24
    assert 24 < frames._enough(np.full(100, 0.15)) < 48
    assert frames._enough(np.full(100, 1.0)) == 48
