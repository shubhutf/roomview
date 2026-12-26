"""Real sizes from floor tiles, without a tape.

Tiles are the best ruler in a room: all the same size, laid from wall to wall, and nearly every
Indian floor has them. Each photo of the floor is matched with a square grid. That gives the camera's
true height, tilt and place *in tiles* for that photo, whatever the depth network thought. Photos
that show the same piece of floor are then linked, so every tile line gets one number for the whole
room. A wall's length is the number of the line at one end minus the number at the other, cut
pieces included. Nothing here guesses: a wall with no clear row of tiles gets no answer.
"""
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .layout import SIDES, surface
from .settle import _grid, _on_plane

PX = 200                    # pixels per metre of the flat floor picture
BIN = 0.005                 # metres
LINE = 0.012                # a dark spot this close to a grid line, in tiles, belongs to it
ODD = 0.125        # tiles are all equal: a size that is off by more than this is a mistake


@dataclass
class View:
    """One photo that shows the tile grid. Places are in tiles, from the camera's foot."""
    frame: int
    turn: np.ndarray            # room direction of a ray -> its direction above the grid
    height: float               # of the camera, in tiles
    shift: np.ndarray           # the camera's foot on the grid
    seen: float                 # share of the grid lines in view that really are there
    lines: int
    area: float                 # of floor in view, in square metres of the unscaled model


def _rays(rec, lay, i, uv):
    """Directions, in the room, of points given as shares of the photo (0 to 1)."""
    h, w = rec.depth[i].shape
    K = rec.K[i]
    d = np.stack([(uv[:, 0] * w - K[0, 2]) / K[0, 0], (uv[:, 1] * h - K[1, 2]) / K[1, 1],
                  np.ones(len(uv))], 1)
    return d @ rec.c2w[i, :3, :3].T @ lay.R.T


def _dark_lines(rec, i, P, normal):
    """Every spot of clear floor in a photo: place on the floor, place in the photo, how much it
    looks like a thin dark line."""
    u, v, ok = _on_plane(rec, i, P, normal)
    if ok.mean() < 0.015:
        return None
    grey = cv2.cvtColor(rec.images[i], cv2.COLOR_RGB2GRAY)
    r, c = np.where(ok)
    cut = np.s_[r.min():r.max() + 1, c.min():c.max() + 1]
    u, v, ok = u[cut], v[cut], ok[cut]
    H, W = grey.shape
    flat = cv2.remap(grey, (u * W).astype(np.float32), (v * H).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inside = cv2.erode(ok.astype(np.uint8), np.ones((11, 11), np.uint8), borderValue=0) > 0
    if inside.sum() < 4000:                              # less than a tenth of a square metre
        return None
    thin = cv2.morphologyEx(cv2.GaussianBlur(flat, (0, 0), 0.8), cv2.MORPH_BLACKHAT,
                            np.ones((5, 5), np.uint8)).astype(float)[inside]
    mid = np.median(thin)
    dark = np.clip((thin - mid) / (np.median(np.abs(thin - mid)) + 0.5) - 2, 0, 2)
    y, x = np.nonzero(inside)
    return np.c_[x + c.min(), y + r.min()] / PX, np.c_[u[inside], v[inside]], dark


def _strength(a, dark, least=0.3):
    """How dark the floor is along each straight line across it, where the line is long enough."""
    k = ((a - a.min()) / BIN).astype(int)
    h, m = (np.convolve(np.bincount(k, w), np.ones(3), "same") for w in (dark, None))
    return a.min(), np.where(m > 3 * least * PX * BIN * PX, h / np.maximum(m, 1), np.nan)


def _first_guesses(X, dark, tile, reach=(0.78, 1.28), keep=4):
    """Turn, tile size and offsets that put grid lines on dark lines, best first."""
    Z = X - X.mean(0)
    sizes = np.arange(tile * reach[0], tile * reach[1], 0.006)
    found = []
    for t in np.radians(np.arange(-16, 16.1, 1)):
        ways = [_strength(Z @ [np.cos(t), np.sin(t)], dark), _strength(Z @ [-np.sin(t), np.cos(t)], dark)]
        for p in sizes:
            score, at = 0.0, []
            for lo, d in ways:
                ok = np.isfinite(d)
                where = ((lo + BIN * (np.nonzero(ok)[0] + 0.5)) % p / BIN).astype(int)
                n = int(p / BIN) + 1
                m = np.bincount(where, None, n)
                f = np.bincount(where, np.minimum(d[ok], 3), n) / np.maximum(m, 1) * np.sqrt(m)
                at.append((int(f.argmax()) + 0.5) * BIN)
                score += f.max()
            found.append((score, t, p, *at))
    found.sort(reverse=True)
    best = []
    for f in found:
        if all(abs(f[1] - g[1]) > 0.04 or abs(f[2] / g[2] - 1) > 0.05 for g in best):
            best.append(f)
        if len(best) == keep:
            break
    return best


def _turn(w):
    return cv2.Rodrigues(np.asarray(w, float))[0]


def _on_grid(rays, turn, height, shift):
    d = rays @ turn.T
    return d[:, [0, 2]] * (height / np.maximum(-d[:, 1:2], 1e-3)) + shift


def _fit(rays, dark, turn, height, shift):
    """Move the camera until dark spots lie on whole-numbered lines."""
    m = dark > 0.8
    r, w0 = rays[m], dark[m]
    if len(r) > 6000:
        pick = np.random.default_rng(0).choice(len(r), 6000, False)
        r, w0 = r[pick], w0[pick]
    if len(r) < 60:
        return None
    start = np.array([0, 0, 0, np.log(height), *shift])
    x = start.copy()

    def place(x):
        return _on_grid(r, _turn(x[:3]) @ turn, np.exp(x[3]), x[4:])
    # A camera is rarely tilted wrong by more than 3 degrees; the grid must earn anything more.
    hold = np.diag([1 / 0.05, 1 / 0.05, 1 / 0.2, 1 / 0.15, 0, 0]) * 0.012 * np.sqrt(len(r)) * 0.3
    for near in (0.08, 0.06, 0.045, 0.03, 0.03, 0.02, 0.02, 0.015, 0.015):
        G = place(x)
        off = G - np.round(G)
        k = np.abs(off).argmin(1)
        row = np.arange(len(r))
        e = off[row, k]
        w = np.sqrt(w0) / (1 + (e / near) ** 2) * (np.abs(e) < 3 * near)
        J = np.empty((len(r), 6))
        for q in range(6):
            step = np.zeros(6)
            step[q] = 1e-5
            J[:, q] = (place(x + step) - G)[row, k] / 1e-5
        A = np.r_[J * w[:, None], hold]
        b = np.r_[-e * w, -hold @ (x - start)]
        x = x + np.linalg.lstsq(A, b, rcond=None)[0]
    return _turn(x[:3]) @ turn, float(np.exp(x[3])), x[4:]


def _there(G, dark):
    """Share of the grid lines in view that are really dark, and how many are long enough."""
    seen, whole, lines = 0.0, 0.0, [0, 0]
    for k in (0, 1):
        n = np.round(G[:, k])
        on = np.abs(G[:, k] - n) < LINE
        for q in np.unique(n[on]):
            m = on & (n == q)
            along = (G[m, 1 - k] / 0.03).astype(int)
            along -= along.min()
            best = np.zeros(along.max() + 1)
            np.maximum.at(best, along, dark[m])
            there = np.bincount(along) > 0
            if there.sum() * 0.03 < 0.35:
                continue
            hit = (best[there] > 0.8).mean()
            seen, whole = seen + hit * there.sum(), whole + there.sum()
            lines[k] += hit > 0.5
    return seen / max(whole, 1), lines


def look(rec, lay, i, tile, P=None, got=None) -> View | None:
    """Match the tile grid in one photo. `tile` is in metres of the unscaled model."""
    P = _grid(lay, "floor", PX) if P is None else P
    got = got or _dark_lines(rec, i, P, lay.R[1])
    if got is None:
        return None
    X, uv, dark = got
    rays = _rays(rec, lay, i, uv)
    eye = lay.R @ rec.c2w[i, :3, 3]
    eye = np.array([eye[0] - lay.lo[0], eye[1] - lay.lo[1], eye[2] - lay.lo[2]])
    best = None
    for _, t, p, a, b in _first_guesses(X, dark, tile):
        flat = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        turn = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
        shift = (flat @ (eye[[0, 2]] - X.mean(0)) - [a, b]) / p
        fit = _fit(rays, dark, turn, eye[1] / p, shift)
        if fit is None:
            continue
        share, lines = _there(_on_grid(rays, *fit), dark)
        # One line each way fixes the place but not the size; the network's size is kept then.
        good = share * min(sum(lines), 5) ** 0.5
        if min(lines) >= 1 and sum(lines) >= 3 and (best is None or good > best[0]):
            best = good, View(i, *fit, share, sum(lines), len(X) / PX ** 2)
    return best and best[1]


def _plane(P, N, near=0.03):
    """A flat surface through noisy points: its direction and distance."""
    n = np.median(N, 0)
    n /= np.linalg.norm(n)
    d = np.median(P @ n)
    for _ in range(6):
        m = np.abs(P @ n - d) < near
        if m.sum() < 30:
            return None
        c = P[m].mean(0)
        n2 = np.linalg.svd(P[m] - c, full_matrices=False)[2][-1]
        n = n2 if n2 @ n > 0 else -n2
        d = c @ n
    return n, d, int((np.abs(P @ n - d) < near).sum())


def _fronts(lay, side, deep=0.9) -> list[float]:
    """A wall and the big flat fronts that stand up to `deep` metres before it, like a cupboard."""
    wall, face = lay.offset(side), SIDES[side][1]
    lead = max((c.area for c in lay.candidates[side]), default=0)
    return [wall] + [c.offset for c in lay.candidates[side]
                     if c.area > 0.25 * lead and 0.25 < (c.offset - wall) * face < deep]


def ends(rec, lay, view: View, step=0.02, reach=0.3) -> dict:
    """Where the floor stops at each wall in this photo: side -> (place on the grid, how many
    centimetre-wide strips of floor stop there).

    Walking over the grid away from the camera, the first thing that rises from the floor is the
    foot of a wall, or furniture. Only stops near the app's own wall count, so a bed does not.
    Where a cupboard hides the foot of the wall, the floor stops at its front; the 3D model knows
    how far that front stands before the wall, and that is added."""
    i = view.frame
    p, n, ok = surface(rec, i)
    h, w = rec.depth[i].shape
    p, n = p @ lay.R.T - lay.lo, n @ lay.R.T
    flat = ok & (n[..., 1] > 0.9) & (p[..., 1] < 0.6)
    if flat.sum() < 200:
        return {}
    level = _plane(p[flat], n[flat])
    if level is None:
        return {}
    above = (p @ level[0] - level[1]).astype(np.float32)
    # Grid places around the camera, and the depth pixel that shows each of them.
    c = [np.arange(np.floor(view.shift[k]) - 4, np.floor(view.shift[k]) + 5, step) for k in (0, 1)]
    gx, gz = np.meshgrid(*c)
    ray = np.stack([gx - view.shift[0], np.full(gx.shape, -view.height), gz - view.shift[1]], -1)
    cam = ray @ (view.turn @ lay.R @ rec.c2w[i, :3, :3])
    z = np.maximum(cam[..., 2], 1e-6)
    K = rec.K[i]
    u = cam[..., 0] / z * K[0, 0] + K[0, 2]
    v = cam[..., 1] / z * K[1, 1] + K[1, 2]
    here = (cam[..., 2] > 0) & (u > 3) & (u < w - 3) & (v > 3) & (v < h - 3)
    here &= np.hypot(gx - view.shift[0], gz - view.shift[1]) < 1.7 * view.height
    rise = cv2.remap(above, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
    floor, thing = here & (np.abs(rise) < 0.03), here & (rise > 0.045)
    eye = lay.R @ rec.c2w[i, :3, 3] - lay.lo
    tile = eye[1] / view.height
    # A spot above the floor is nearer than the place on the floor it hides.
    nearer = 1 - np.clip(rise / max(eye @ level[0] - level[1], 0.3), 0, 0.5)
    out = {}
    for side, (axis, face) in SIDES.items():
        if axis == 1 or lay.chosen[side] is None:
            continue
        k = 0 if axis == 0 else 1
        F, T, S = (floor, thing, nearer) if k == 0 else (floor.T, thing.T, nearer.T)
        at = c[k]
        if face > 0:                                     # always walk away from the room
            F, T, S, at = F[:, ::-1], T[:, ::-1], S[:, ::-1], at[::-1]
        fronts = _fronts(lay, side)
        near = view.shift[k] + (np.array(fronts) - lay.lo[axis] - eye[axis]) / tile
        stops = []
        for f, t, s in zip(F, T, S):
            run = np.convolve(t, np.ones(3), "valid") == 3
            for q in np.nonzero(run)[0]:
                if f[max(q - 8, 0):q].sum() >= 4 and np.abs(at[q] - near).min() < reach / tile:
                    real = view.shift[k] + (at[q:q + 3] - view.shift[k]) * s[q:q + 3]
                    stops.append(float(np.median(real)))
                    break
        if len(stops) * step < 0.15:                     # less than 10 cm of the wall's foot
            continue
        stops = np.array(stops)
        # The foot of a wall is one straight line; take the place where most strips stop.
        close = np.abs(stops[:, None] - stops) < 0.03
        q = int(close.sum(1).argmax())
        foot = float(stops[close[q]].mean())
        front = fronts[int(np.abs(foot - near).argmin())]
        out[side] = foot + (fronts[0] - front) / tile, int(close[q].sum())
    return out


# ---- linking photos --------------------------------------------------------------------------
def _spots(rec, lay, i, sift):
    """Small details of the tiles themselves: speckles, veins, scratches."""
    p, n, ok = surface(rec, i)
    floor = ok & (n @ lay.R[1] > 0.9) & ((p @ lay.R[1]) - lay.lo[1] < 0.5)
    if floor.mean() < 0.04:
        return None
    grey = cv2.cvtColor(rec.images[i], cv2.COLOR_RGB2GRAY)
    H, W = grey.shape
    mask = cv2.resize(cv2.erode(floor.astype(np.uint8), np.ones((3, 3))), (W, H),
                      interpolation=cv2.INTER_NEAREST)
    k, d = sift.detectAndCompute(cv2.createCLAHE(4.0, (8, 8)).apply(grey), mask)
    if d is None or len(k) < 20:
        return None
    return (np.array([q.pt for q in k]) / [W, H],
            np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1)).astype(np.float32))


def links(rec, lay, ahead=3, least=25) -> list:
    """Pairs of photos that show the same tiles, with the rays to what they share."""
    sift = cv2.SIFT_create(3000, contrastThreshold=0.008, edgeThreshold=20)
    F = {i: s for i in range(len(rec.images)) if (s := _spots(rec, lay, i, sift)) is not None}
    ids, out = sorted(F), []
    size = np.array(rec.images[0].shape[1::-1])
    for a, i in enumerate(ids):
        for j in ids[a + 1:a + 1 + ahead]:
            pairs = cv2.BFMatcher().knnMatch(F[i][1], F[j][1], k=2)
            good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.85 * m[1].distance]
            if len(good) < least:
                continue
            A = F[i][0][[m.queryIdx for m in good]]
            B = F[j][0][[m.trainIdx for m in good]]
            _, same = cv2.findHomography(A * size, B * size, cv2.USAC_MAGSAC, 3.0, maxIters=5000)
            if same is None or same.sum() < least:       # the floor is flat, so one homography
                continue
            same = same.ravel() > 0
            out.append((i, j, _rays(rec, lay, i, A[same]), _rays(rec, lay, j, B[same])))
    return out


def _from_points(rays, G, rec, lay, i):
    """A camera from points whose place on the grid is known."""
    if not np.isfinite(G).all() or np.linalg.eigvalsh(np.cov(G.T))[0] < 0.08 ** 2:
        return None                                      # all in one spot or on one line
    back = lay.R @ rec.c2w[i, :3, :3]
    cam = rays @ back
    X = np.c_[G[:, 0], -G[:, 1], np.zeros(len(G))]       # OpenCV wants a flat thing at z = 0
    ok, r, t = cv2.solvePnP(X, cam[:, :2] / cam[:, 2:], np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    R = cv2.Rodrigues(r)[0] @ np.array([[1, 0, 0], [0, 0, -1], [0, 1.0, 0]])
    eye = (-R.T @ t).ravel()
    return (R.T @ back.T, float(eye[1]), eye[[0, 2]]) if eye[1] > 0.3 else None


def _solve_row(cams: dict, dark: dict, joins: list, rounds=(0.06, 0.04, 0.03, 0.02, 0.015, 0.015)):
    """All photos of one row at once: tile lines on whole numbers, shared spots in one place."""
    ids = sorted(cams)
    at = {i: 6 * k for k, i in enumerate(ids)}
    rng = np.random.default_rng(0)
    pick = {}
    for i in ids:
        r, w = dark[i][:2]
        m = np.nonzero(w > 0.8)[0]
        m = rng.choice(m, 2500, False) if len(m) > 2500 else m
        pick[i] = r[m], w[m]
    joins = [(i, j, a[s], b[s]) for i, j, a, b in joins if i in cams and j in cams
             for s in [rng.permutation(len(a))[:80]]]

    def jac(r, cam):
        G = _on_grid(r, *cam)
        J = np.empty((len(r), 2, 6))
        for q in range(6):
            s = np.zeros(6)
            s[q] = 1e-5
            J[:, :, q] = (_on_grid(r, _turn(s[:3]) @ cam[0], cam[1] * np.exp(s[3]), cam[2] + s[4:])
                          - G) / 1e-5
        return G, J

    for near in rounds:
        N = 6 * len(ids)
        A, b = np.eye(N) * 1e-3, np.zeros(N)
        for i in ids:
            r, w0 = pick[i]
            if len(r) < 60:
                continue
            G, J = jac(r, cams[i])
            off = G - np.round(G)
            k = np.abs(off).argmin(1)
            row = np.arange(len(r))
            e = off[row, k]
            w = w0 / (1 + (e / near) ** 2) ** 2 * (np.abs(e) < 3 * near)
            Jk = J[row, k]
            s = np.s_[at[i]:at[i] + 6]
            A[s, s] += (Jk * w[:, None]).T @ Jk
            b[s] -= (Jk * w[:, None]).T @ e
        for i, j, ra, rb in joins:
            Ga, Ja = jac(ra, cams[i])
            Gb, Jb = jac(rb, cams[j])
            e = Ga - Gb
            w = 4 / (1 + ((e ** 2).sum(1) / near ** 2)) ** 2
            si, sj = np.s_[at[i]:at[i] + 6], np.s_[at[j]:at[j] + 6]
            for c in (0, 1):
                P, Q = Ja[:, c] * w[:, None], Jb[:, c] * w[:, None]
                A[si, si] += P.T @ Ja[:, c]
                A[sj, sj] += Q.T @ Jb[:, c]
                A[si, sj] -= P.T @ Jb[:, c]
                A[sj, si] -= Q.T @ Ja[:, c]
                b[si] -= P.T @ e[:, c]
                b[sj] += Q.T @ e[:, c]
        x = np.linalg.solve(A, b)
        cams = {i: (_turn(x[at[i]:at[i] + 3]) @ c[0], c[1] * float(np.exp(x[at[i] + 3])),
                    c[2] + x[at[i] + 4:at[i] + 6]) for i, c in cams.items()}
    return cams


def rows(rec, lay, tile) -> list[dict[int, View]]:
    """Groups of photos that share one numbering of the tile lines."""
    P = _grid(lay, "floor", PX)
    found, dark = {}, {}
    for i in range(len(rec.images)):
        got = _dark_lines(rec, i, P, lay.R[1])
        if got is None:
            continue
        dark[i] = _rays(rec, lay, i, got[1]), got[2], len(got[0]) / PX ** 2
        v = look(rec, lay, i, tile, P, got)
        if v is not None:
            found[i] = v
    joins = [k for k in links(rec, lay) if k[0] in dark and k[1] in dark]
    out, left = [], set(found)
    while left:
        # Start from the photo that fits the grid best and walk to its neighbours from there.
        seed = max(left, key=lambda i: found[i].seen * min(found[i].lines, 5))
        cams = {seed: (found[seed].turn, found[seed].height, found[seed].shift)}
        while True:
            step = [(len(a), i, j, a, b) for i, j, a, b in joins if (i in cams) != (j in cams)]
            new = None
            for _, i, j, a, b in sorted(step, key=lambda s: -s[0]):
                if i in cams:
                    new = j, _from_points(b, _on_grid(a, *cams[i]), rec, lay, j)
                else:
                    new = i, _from_points(a, _on_grid(b, *cams[j]), rec, lay, i)
                if new[1] is not None:
                    break
                new = None
            if new is None:
                break
            cams[new[0]] = new[1]
            cams = _solve_row(cams, dark, joins)
        group = {}
        for i, c in cams.items():
            share, lines = _there(_on_grid(dark[i][0], *c), dark[i][1])
            group[i] = View(i, *c, share, sum(lines), dark[i][2])
        out.append(group)
        left -= set(cams)
    return _join(rec, lay, out)


def _join(rec, lay, groups, wrong=0.22) -> list[dict[int, View]]:
    """Rows that never share a tile get one numbering from where the cameras stood.

    The 3D model knows the way from one photo to another to within a few centimetres, and lines
    are 60 cm apart, so the way between two rows must come out as a whole number of tiles. If it
    does not, or the photos disagree about the number, the rows stay apart."""
    eye = rec.c2w[:, :3, 3] @ lay.R.T - lay.lo
    rows = []
    for g in groups:
        # A photo that the model has turned the wrong way would number the lines across.
        ok = {i: v for i, v in g.items() if v.seen > 0.7 and v.lines >= 3 and v.turn[0, 0] > 0.93}
        if ok:
            rows.append((dict(g), ok))
    rows.sort(key=lambda r: -sum(v.area * v.seen for v in r[1].values()))
    tile = np.median([eye[i, 1] / v.height for _, ok in rows for i, v in ok.items()] or [1])

    def way(a, b):
        """Whole tiles to add to b's numbers to continue a's, and how well the photos agree."""
        near = sorted((np.linalg.norm(eye[i, [0, 2]] - eye[j, [0, 2]]), i, j) for i in a for j in b)
        gap = np.array([(eye[j] - eye[i])[[0, 2]] / tile - (b[j].shift - a[i].shift)
                        for _, i, j in near[:7]])
        mid = np.median(gap, 0)
        off = np.abs(gap - np.round(mid)).max(1)
        return np.round(mid), float(np.median(off))

    k = 0
    while k < len(rows):
        whole, ok = rows[k]
        best = None
        for q in range(k + 1, len(rows)):
            add, off = way(ok, rows[q][1])
            if off < wrong and (best is None or off < best[0]):
                best = off, q, add
        if best is None:
            k += 1
            continue
        _, q, add = best
        new, sure = rows.pop(q)
        moved = {i: replace(v, shift=v.shift + add) for i, v in new.items()}
        whole.update(moved)
        ok.update({i: moved[i] for i in sure})
    return sorted([r[0] for r in rows], key=lambda g: -len(g))


# ---- the answer ------------------------------------------------------------------------------
def _tile_sizes(rec, lay, views) -> np.ndarray:
    """How big the 3D model shows a tile in each photo, in the model's own metres."""
    return np.array([(lay.R @ rec.c2w[v.frame, :3, 3] - lay.lo)[1] / v.height for v in views])


def _agreeing(rec, lay, views, most=ODD) -> list[View]:
    """The photos in which the 3D model shows a tile of about the same size.

    All tiles are equal. A photo in which they look much bigger or smaller than in the others
    stands at the wrong height in the model, so where it puts the walls is wrong as well."""
    if not views:
        return []
    size = _tile_sizes(rec, lay, views)
    return [v for v, s in zip(views, size) if abs(s / np.median(size) - 1) < most]


def count(rec, lay, tile: float, groups=None) -> dict:
    """Tiles from wall to wall: axis (0 width, 2 length) -> tiles, how sure, and the photos used.

    An axis is left out when no unbroken row of photos shows the tiles at both of its walls."""
    out = {}
    for group in rows(rec, lay, tile) if groups is None else groups:
        good = _agreeing(rec, lay, [v for v in group.values() if v.seen > 0.7 and v.lines >= 3])
        stops = {}
        for v in good:
            for side, (at, strips) in ends(rec, lay, v).items():
                stops.setdefault(side, []).append((at, strips, v.frame))
        for axis, a, b in ((0, "left", "right"), (2, "far", "door")):
            if a not in stops or b not in stops:
                continue
            place, spread = [], []
            for side in (a, b):
                at, w = np.array(stops[side])[:, :2].T
                place.append(np.average(at, weights=w))
                spread.append(max(np.ptp(at) / 2, 0.07))     # 0.07 of a tile is about 4 cm
            n = abs(place[1] - place[0])
            # The count must also give the tile size that the photos show.
            shown = np.median(_tile_sizes(rec, lay, good))
            if abs(lay.size[axis] / max(n, 1e-6) / shown - 1) > ODD:
                continue
            sigma = float(np.hypot(*spread) / n)
            if axis not in out or sigma < out[axis]["sigma"]:
                out[axis] = {"tiles": float(n), "sigma": sigma,
                             "frames": sorted({q[2] for side in (a, b) for q in stops[side]}),
                             "row": sorted(group)}
    return out
