"""Pick the frames worth reconstructing from: sharp ones, spread evenly over camera motion.

Even spacing in *time* wastes frames where the person stood still and leaves gaps where
they turned quickly, so frames are spaced by how far the picture moved instead.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

TEXTURE_LONG_SIDE = 1280


@dataclass
class Frame:
    time_s: float
    sharpness: float
    image: np.ndarray  # RGB uint8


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

    max_frames = max_frames or int(np.clip(i / fps / 2.5, 24, 32))
    keep = _choose(np.array(sharp), np.array(motion), max_frames)
    wanted = {ids[k]: k for k in keep}

    # Pass 2: decode only the chosen frames at texture resolution.
    cap, turn = _open(video)
    out, i, last = [], 0, max(wanted)
    while i <= last and cap.grab():
        if i in wanted:
            ok, bgr = cap.retrieve()
            if ok:
                rgb = _upright(cv2.cvtColor(_shrink(bgr, TEXTURE_LONG_SIDE), cv2.COLOR_BGR2RGB), turn)
                out.append(Frame(i / fps, float(sharp[wanted[i]]), rgb))
        i += 1
    cap.release()
    return out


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


def _choose(sharp: np.ndarray, motion: np.ndarray, n: int) -> list[int]:
    if len(sharp) <= n:
        return list(range(len(sharp)))
    # A small constant keeps very still clips from collapsing to one spot.
    path = np.cumsum(motion + 0.1 * max(motion.mean(), 1e-4))
    edges = np.linspace(path[0], path[-1], n + 1)
    keep = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = np.where((path >= lo) & (path <= hi))[0]
        idx = idx[idx > keep[-1]] if keep else idx
        if len(idx):
            keep.append(int(idx[np.argmax(sharp[idx])]))
    return keep
