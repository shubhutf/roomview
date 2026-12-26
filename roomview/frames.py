"""Pick the frames worth reconstructing from: sharp ones, spread evenly over camera motion.

Even spacing in *time* wastes frames where the person stood still and leaves gaps where
they turned quickly, so frames are spaced by how far the picture moved instead.
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

TEXTURE_LONG_SIDE = 1280


@dataclass
class Frame:
    time_s: float
    sharpness: float
    image: np.ndarray  # RGB uint8
    # Details followed through the video to the next chosen frame: x, y here and x, y there,
    # as fractions of the picture. They tie frames together where a wall is almost blank.
    follow: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    # The same towards video frames half way to the next chosen one: details of this frame and
    # details of the next one, each as x, y there and x, y in the frame between them. When the
    # phone turns too far for the two to share anything, both still share it with that frame.
    between: list = field(default_factory=list)


def _shrink(img: np.ndarray, long_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


TURN = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def _open(video) -> tuple[cv2.VideoCapture, int | None]:
    """Phones store upright videos sideways plus a rotation tag. Some OpenCV builds apply the
    tag and some ignore it, so switch that off and turn the frames ourselves."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("Could not open this video. Try an MP4 or MOV file.")
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    return cap, TURN.get(round(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360)


def _upright(img: np.ndarray, turn: int | None) -> np.ndarray:
    return img if turn is None else cv2.rotate(img, turn)


def extract_frames(video: str | Path, max_frames: int = 0, scan_fps: float = 8.0) -> list[Frame]:
    cap, turn = _open(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not 1 <= fps <= 480:
        fps = 30.0
    step = max(1, round(fps / scan_fps))

    # Pass 1: small grey frames only, to score sharpness and motion.
    ids, sharp, motion = [], [], []
    prev, i = None, 0
    while cap.grab():
        if i % step == 0:
            ok, bgr = cap.retrieve()
            if not ok:
                break
            grey = cv2.cvtColor(_shrink(bgr, 320), cv2.COLOR_BGR2GRAY)
            sharp.append(cv2.Laplacian(grey, cv2.CV_64F).var())
            motion.append(0.0 if prev is None else _motion(prev, grey))
            ids.append(i)
            prev = grey
        i += 1
    cap.release()
    if len(ids) < 4:
        raise ValueError("This video is too short. Film at least 10 seconds of the room.")

    sharp, motion = np.array(sharp), np.array(motion)
    keep = _choose(sharp, motion, max_frames or _enough(motion))
    wanted = {ids[k]: k for k in keep}

    # Pass 2: decode only the chosen frames at texture resolution.
    cap, turn = _open(video)
    out, i, last, trail = [], 0, max(wanted), None
    often = max(1, round(fps / 20))
    while i <= last and cap.grab():
        if i in wanted or i % often == 0:
            ok, bgr = cap.retrieve()
            if ok:
                grey = _upright(cv2.cvtColor(_shrink(bgr, 640), cv2.COLOR_BGR2GRAY), turn)
                if trail:
                    trail.to(grey)
                if i in wanted:
                    rgb = _upright(cv2.cvtColor(_shrink(bgr, TEXTURE_LONG_SIDE),
                                                cv2.COLOR_BGR2RGB), turn)
                    if trail and out:
                        out[-1].follow = trail.result()
                        out[-1].between = _halfway(trail)
                    out.append(Frame(i / fps, float(sharp[wanted[i]]), rgb))
                    trail = _Trail(grey)
        i += 1
    cap.release()
    return out


class _Trail:
    """Follows small details of one picture through the video."""

    def __init__(self, grey, ready=False):
        self.clahe = cv2.createCLAHE(3.0, (8, 8))        # brings out tile joints and plaster
        self.last = grey if ready else self.clahe.apply(grey)
        pts = cv2.goodFeaturesToTrack(self.last, 1200, 0.003, 7)
        self.start = np.zeros((0, 2), np.float32) if pts is None else pts.reshape(-1, 2)
        self.now = self.start.copy()
        self.seen, self.path = [self.last], [self.result()]

    def to(self, grey, ready=False):
        grey = grey if ready else self.clahe.apply(grey)
        if len(self.now):
            look = dict(winSize=(21, 21), maxLevel=3)
            there, a, _ = cv2.calcOpticalFlowPyrLK(self.last, grey, self.now[:, None], None, **look)
            back, b, _ = cv2.calcOpticalFlowPyrLK(grey, self.last, there, None, **look)
            h, w = grey.shape
            there, back = there.reshape(-1, 2), back.reshape(-1, 2)
            ok = (a.ravel() == 1) & (b.ravel() == 1)
            ok &= np.linalg.norm(back - self.now, axis=1) < 0.7      # the way back must agree
            ok &= ((there > 8) & (there < [w - 8, h - 8])).all(1)
            self.start, self.now = self.start[ok], there[ok]
        self.last = grey
        self.seen.append(grey)
        self.path.append(self.result())

    def result(self) -> np.ndarray:
        h, w = self.last.shape
        return np.concatenate([self.start / [w, h], self.now / [w, h]], 1).astype(np.float32)


def _halfway(there: _Trail, most=12) -> list:
    """Follows the details of the next frame back towards this one, and keeps the video frames
    where both sets of details are still in view."""
    back = _Trail(there.seen[-1], ready=True)
    for grey in there.seen[-2::-1]:
        back.to(grey, ready=True)
        if len(back.now) < 15:
            break
    n = len(there.seen)
    both = [k for k in range(n) if n - 1 - k < len(back.path)
            and min(len(there.path[k]), len(back.path[n - 1 - k])) >= 15]
    if len(both) > most:
        both = [both[k] for k in np.linspace(0, len(both) - 1, most).round().astype(int)]
    return [(there.path[k], back.path[n - 1 - k]) for k in both]


def _motion(a: np.ndarray, b: np.ndarray) -> float:
    """Median feature displacement between two frames, as a fraction of image width."""
    pts = cv2.goodFeaturesToTrack(a, 150, 0.01, 8)
    if pts is None:
        return 0.02
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None)
    ok = ok.ravel() == 1
    if ok.sum() < 8:
        return 0.15  # lost everything: the camera moved a lot
    return float(np.median(np.linalg.norm((nxt - pts)[ok], axis=-1)) / a.shape[1])


def _enough(motion: np.ndarray, step=0.42) -> int:
    """So many frames that neighbours share more than half of the picture."""
    return int(np.clip(np.ceil(motion.sum() / step), 24, 48))


def _choose(sharp: np.ndarray, motion: np.ndarray, n: int) -> list[int]:
    if len(sharp) <= n:
        return list(range(len(sharp)))
    # A small constant keeps very still clips from collapsing to one spot.
    path = np.cumsum(motion + 0.1 * max(motion.mean(), 1e-4))
    edges = np.linspace(path[0], path[-1], n + 1)
    keep = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        # Only the middle half of each step, or two picks could end up almost two steps apart
        # and share nothing.
        mid, reach = (lo + hi) / 2, (hi - lo) / 4
        idx = np.where(np.abs(path - mid) <= reach)[0]
        if not len(idx):
            idx = np.array([np.argmin(np.abs(path - mid))])
        idx = idx[idx > keep[-1]] if keep else idx
        if len(idx):
            keep.append(int(idx[np.argmax(sharp[idx])]))
    return keep
