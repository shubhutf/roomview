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
