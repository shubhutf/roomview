"""Depth maps -> an upright room with a floor, a ceiling and four walls.

Rooms are mostly made of planes at right angles, so instead of trusting single points we
let every surface patch vote for the plane it lies on. A wall is a strong peak in those
votes. Several peaks can exist per side (a wardrobe front, the wall, a mirror's fake room
behind it); all of them are kept as candidates so the agent can overrule the default.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .reconstruct import Reconstruction

# Room frame: +y is up, and someone entering through the door looks along -z.
SIDES = {
    "left": (0, +1), "right": (0, -1),          # (axis, direction the surface faces)
    "far": (2, +1), "door": (2, -1),
    "floor": (1, +1), "ceiling": (1, -1),
}
VOXEL = 0.04
RECESS = 0.25              # surfaces of one wall can sit this far apart, metres


@dataclass
class Candidate:
    offset: float      # position along the side's axis, metres
    area: float        # how much of this plane was actually seen, square metres
    height: float      # vertical spread of what was seen (walls only)
    width: float       # horizontal spread of what was seen
    beyond: float      # surface seen further out than this plane, square metres


@dataclass
class Layout:
    R: np.ndarray                                   # world -> room rotation
    candidates: dict[str, list[Candidate]]
    chosen: dict[str, int | None]                   # index into candidates, None = not seen
    fallback: dict[str, float]                      # used when a side was not seen
    notes: list[str] = field(default_factory=list)
    steps: dict[str, list[float]] = field(default_factory=dict)     # real second layers of a wall

    def offset(self, side: str) -> float:
        i = self.chosen[side]
        return self.fallback[side] if i is None else self.candidates[side][i].offset

    def sheets(self, side: str) -> list[float]:
        """The wall itself, and big parts of it that are set back or stand out a little."""
        return [self.offset(side)] + getattr(self, "steps", {}).get(side, [])

    @property
    def lo(self) -> np.ndarray:
        return np.array([self.offset("left"), self.offset("floor"), self.offset("far")])

    @property
    def hi(self) -> np.ndarray:
        return np.array([self.offset("right"), self.offset("ceiling"), self.offset("door")])

    @property
    def size(self) -> np.ndarray:
        """width (left-right), height, depth (door-far) in unscaled metres."""
        return self.hi - self.lo


def surface(rec: Reconstruction, i: int):
    """Points, normals (facing the camera) and a validity mask for frame i, world frame."""
    d, K = rec.depth[i], rec.K[i]
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
    # Slopes come from slightly blurred depth over +-3 px, so pixel noise mostly cancels.
    ds = cv2.GaussianBlur(d, (0, 0), 1.5)
    soft = np.stack([(u - K[0, 2]) / K[0, 0] * ds, (v - K[1, 2]) / K[1, 1] * ds, ds], -1)
    dx, dy = np.zeros_like(cam), np.zeros_like(cam)
    dx[:, 3:-3] = soft[:, 6:] - soft[:, :-6]
    dy[3:-3] = soft[6:] - soft[:-6]
    n = np.cross(dy, dx)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    view = cam / (np.linalg.norm(cam, axis=-1, keepdims=True) + 1e-12)
    facing = -(n * view).sum(-1)
    n[facing < 0] *= -1
    facing = np.abs(facing)
    ok = facing > 0.17                                   # not seen at a grazing angle
    ok &= rec.conf[i] >= np.quantile(rec.conf[i], 0.1)
    ok[:4] = ok[-4:] = False
    ok[:, :4] = ok[:, -4:] = False
    R, t = rec.c2w[i, :3, :3], rec.c2w[i, :3, 3]
    return cam @ R.T + t, n @ R.T, ok


def _collect(rec: Reconstruction):
    """All frames' surface samples, thinned to one per voxel and facing direction."""
    P, N = [], []
    for i in range(len(rec.depth)):
        p, n, ok = surface(rec, i)
        ok[1::2] = False
        ok[:, 1::2] = False
        P.append(p[ok]); N.append(n[ok])
    P, N = np.concatenate(P), np.concatenate(N)
    key = np.concatenate([np.floor(P / VOXEL), np.round(N)], 1).astype(np.int32)
    _, first, inv, count = np.unique(key, axis=0, return_index=True, return_inverse=True,
                                     return_counts=True)
    inv = inv.ravel()
    acc = np.zeros((len(first), 6))
    np.add.at(acc, inv, np.concatenate([P, N], 1))
    acc /= count[:, None]
    acc = acc[count >= 2]
    acc[:, 3:] /= np.linalg.norm(acc[:, 3:], axis=1, keepdims=True) + 1e-12
    return acc[:, :3], acc[:, 3:]


def _find_up(N: np.ndarray, rec: Reconstruction) -> np.ndarray:
    up = -rec.c2w[:, :3, 1].mean(0)                      # people hold phones upright
    up /= np.linalg.norm(up)
    for max_deg in (35, 20, 10, 5, 5):
        c = N @ up
        m = np.abs(c) > np.cos(np.radians(max_deg))
        if m.sum() < 50:
            break
        up = (N[m] * np.sign(c[m])[:, None]).mean(0)
        up /= np.linalg.norm(up)
    return up


def _find_axes(N: np.ndarray, up: np.ndarray, rec: Reconstruction) -> np.ndarray:
    fwd = rec.c2w[0, :3, 2]
    fwd = fwd - up * (fwd @ up)
    if np.linalg.norm(fwd) < 0.2:                        # filming straight down at the start
        fwd = rec.c2w[:, :3, 2].mean(0)
        fwd = fwd - up * (fwd @ up)
    z = -fwd / np.linalg.norm(fwd)
    x = np.cross(up, z)
    side = N[np.abs(N @ up) < 0.2]
    ang = np.degrees(np.arctan2(side @ x, side @ z)) % 90   # walls repeat every 90 degrees
    hist = np.histogram(ang, 90, (0, 90))[0].astype(float)
    smooth = sum(np.roll(hist, k) for k in (-2, -1, 0, 1, 2))
    peak = np.argmax(smooth) + 0.5
    for _ in range(3):
        off = (ang - peak + 45) % 90 - 45
        peak += np.median(off[np.abs(off) < 4])
    turn = np.radians((peak + 45) % 90 - 45)             # smallest turn from "looking in"
    z2 = z * np.cos(turn) + x * np.sin(turn)
    return np.stack([np.cross(up, z2), up, z2])


def _refine_axes(P, N, cams, R: np.ndarray) -> np.ndarray:
    """Turn the room so its axes match planes fitted to whole walls.

    Surface directions of single patches are noisy and pull the average off by a few degrees,
    which would stretch the room. A plane fitted to thousands of points does not have that
    problem.
    """
    for reach in (0.15, 0.08, 0.06):
        Pr, Nr, cr = P @ R.T, N @ R.T, cams @ R.T
        pull = np.zeros((3, 3))
        for axis, sign in SIDES.values():
            for c in _peaks(Pr, Nr, cr, axis, sign)[:3]:
                m = (np.abs(Pr[:, axis] - c.offset) < reach) & (Nr[:, axis] * sign > 0.8)
                X = Pr[m] - Pr[m].mean(0)
                spread, V = np.linalg.eigh(X.T @ X / max(len(X), 1))
                # Only wide, thin patches say anything about direction.
                if len(X) < 200 or spread[1] < 0.09 or spread[0] > 0.1 * spread[1]:
                    continue
                n = V[:, 0] * np.sign(V[axis, 0])
                pull += len(X) * spread[1] * np.outer(np.eye(3)[axis], n)
        # Axes no plane spoke for stay as they are.
        pull += 1e-3 * (np.trace(pull) + 1e-9) * np.eye(3)
        U, _, Vt = np.linalg.svd(pull)
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt @ R
    return R


def _peaks(P, N, cams, axis: int, sign: int) -> list[Candidate]:
    m = N[:, axis] * sign > 0.9
    pos = P[m]
    if len(pos) < 30:
        return []
    vals = pos[:, axis]
    # The surface must be on the outer side of at least most camera positions.
    limit = np.median(cams[:, axis])
    inside = vals * sign < limit * sign
    pos, vals = pos[inside], vals[inside]
    if len(vals) < 30:
        return []
    bin_ = 0.02
    edges = np.arange(vals.min() - 0.2, vals.max() + 0.2, bin_)
    hist = np.histogram(vals, edges)[0].astype(float)
    kernel = np.exp(-0.5 * (np.arange(-6, 7) * bin_ / 0.04) ** 2)
    smooth = np.convolve(hist, kernel, "same")
    others = [a for a in range(3) if a != axis and a != 1]
    found = []
    for k in np.argsort(-smooth):
        centre = (edges[k] + edges[k + 1]) / 2
        if smooth[k] < 0.08 * smooth.max() or len(found) >= 6:
            break
        if any(abs(centre - f.offset) < 0.15 for f in found):
            continue
        near = np.abs(vals - centre) < 0.08
        if near.sum() < 40:
            continue
        offset = float(np.median(vals[near]))
        spread = lambda a: float(np.subtract(*np.percentile(pos[near][:, a], [95, 5])))
        beyond = (vals * sign < (offset - sign * 0.15) * sign).sum() * VOXEL ** 2
        found.append(Candidate(offset, float(near.sum() * VOXEL ** 2), spread(1),
                               spread(others[0]), float(beyond)))
    # Outermost first.
    return sorted(found, key=lambda c: c.offset * sign)


def _pick(cands: list[Candidate], side: str) -> int | None:
    if not cands:
        return None
    best = max(c.area for c in cands)
    for i, c in enumerate(cands):
        big_enough = c.area > max(0.3 * best, 0.6)
        if side in ("floor", "ceiling"):
            if big_enough:
                return i
        elif big_enough and c.height > 0.8:              # taller than a table edge
            return i
    return None


def find_layout(rec: Reconstruction) -> Layout:
    P, N = _collect(rec)
    R = _refine_axes(P, N, rec.c2w[:, :3, 3], _find_axes(N, _find_up(N, rec), rec))
    P, N = P @ R.T, N @ R.T
    cams = rec.c2w[:, :3, 3] @ R.T
    cands, chosen, fallback = {}, {}, {}
    for side, (axis, sign) in SIDES.items():
        cands[side] = _peaks(P, N, cams, axis, sign)
        chosen[side] = _pick(cands[side], side)
        fallback[side] = float(np.percentile(P[:, axis], 1 if sign > 0 else 99))
    notes = [f"The {s} was not clearly filmed, so its position is a guess."
             for s in SIDES if chosen[s] is None]
    lay = Layout(R, cands, chosen, fallback, notes)
    lay.steps = _steps(rec, lay)
    for side, near in lay.steps.items():
        # A window is often set back into its wall. If more of the wall stands a little further
        # in, that part is the wall and the outermost one is only the recess.
        k = max((k for k, c in enumerate(cands[side]) if c.offset in [lay.offset(side), *near]),
                key=lambda k: cands[side][k].area)
        if k != lay.chosen[side]:
            lay.steps[side] = [x for x in [lay.offset(side), *near] if x != cands[side][k].offset]
            lay.chosen[side] = k
    return lay


def _steps(rec, lay, least=0.03) -> dict[str, list[float]]:
    """Which walls really have two layers. A real step shows both depths within one frame;
    if each frame shows only one of them, some frames are simply placed wrong."""
    maybe = {}
    for side, cands in lay.candidates.items():
        at, best = lay.offset(side), max((c.area for c in cands), default=0)
        near = [c.offset for c in cands
                if 0.1 < abs(c.offset - at) < RECESS and c.area > 0.3 * best]
        if near:
            maybe[side] = near
    both = {(s, k): 0 for s, near in maybe.items() for k in near}
    for i in range(len(rec.depth) if maybe else 0):
        P, N, ok = surface(rec, i)
        P, N = P @ lay.R.T, N @ lay.R.T
        for side, near in maybe.items():
            axis, sign = SIDES[side]
            facing = ok & (N[..., axis] * sign > 0.9)
            on = lambda x: (facing & (np.abs(P[..., axis] - x) < 0.05)).mean() > least
            for k in near:
                both[side, k] += on(k) and on(lay.offset(side))
    return {s: [k for k in near if both[s, k] >= 2] for s, near in maybe.items()}
