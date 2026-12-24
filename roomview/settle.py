"""Fine-tune where each photo lands on each flat surface.

One position per camera cannot make everything fit at once: the depth network bends each photo a
little, so when the walls agree the ceiling may still be 20 cm off, and its border is drawn twice.
A wall, a floor or a ceiling is flat, though. There a photo can simply slide, turn and stretch a
little until it agrees with the others. This only changes the paint, never a measurement.
"""
import cv2
import numpy as np

from .layout import SIDES

PER_PAIR = 60                                            # matches kept for two frames
DETAIL, COARSE = 100, 50                                 # pixels per metre
SLIDE = 0.45                                             # metres


def settle(rec, lay) -> list[dict]:
    """For every frame: side -> (turn and stretch, shift) as complex numbers on that surface, in
    room coordinates (floor centre at the origin)."""
    n = len(rec.depth)
    out = [{} for _ in range(n)]
    centre = (lay.lo + lay.hi) / 2
    centre[1] = lay.lo[1]
    for side, (axis, _) in SIDES.items():
        if lay.chosen[side] is None:
            continue
        a, b = [k for k in range(3) if k != axis]
        corner = lay.lo[a] - centre[a] + 1j * (lay.lo[b] - centre[b])
        rows = _by_detail(rec, lay, side) + (_by_lines(rec, lay) if side == "ceiling" else [])
        if not rows:
            continue
        turn, shift = _agree([(i, j, x + corner, y + corner, d) for i, j, x, y, d in rows], n)
        for i in {k for r in rows for k in r[:2]}:
            out[i][side] = turn[i], shift[i]
    return out


def height_fix(rec, lay) -> float:
    """The ceiling height at which photos taken from different spots agree, as a share of the
    height the depth network saw.

    If a ceiling is assumed 7% too far above the cameras, two photos taken 3 m apart put the same
    detail 7% of 3 m apart. So the disagreement tells the true height, without any known size.
    It only corrects the measurement (1 = no change). The model itself is built from the depth
    as it was seen, which fits the photos better."""
    if lay.chosen["ceiling"] is None:
        return 1.0
    eye = rec.c2w[:, :3, 3] @ lay.R.T
    spot = eye[:, 0] + 1j * eye[:, 2]
    A, B, used = [], [], set()
    for i, j, x, y, d in _by_detail(rec, lay, "ceiling") + _by_lines(rec, lay):
        apart = spot[j] - spot[i]
        across = [1, 1j] if d is None or not np.allclose(d, d[0]) else [d[0]]
        for n in across:
            step = (np.conj(n) * apart).real
            if abs(step) > 1:                            # closer cameras say too little
                A.append(step)
                B.append(np.median((np.conj(n) * (y - x)).real))
                used |= {i, j}
    if len(A) < 4 or len(used) < 4:
        return 1.0
    A, B = np.array(A), np.array(B)
    tries = np.arange(-0.12, 0.121, 0.0025)              # share of the height above the camera
    miss = [(1 - 1 / (1 + ((B + e * A) / 0.06) ** 2)).mean() for e in tries]
    k = int(np.argmin(miss))
    agree = np.abs(B + tries[k] * A) < 0.08
    if agree.mean() < 0.7 or miss[k] > 0.6 * miss[len(tries) // 2] or k in (0, len(tries) - 1):
        return 1.0                                       # not clearly better than what we had
    above = lay.offset("ceiling") - np.mean(eye[sorted(used), 1])
    return float(1 + above * (1 / (1 + tries[k]) - 1) / lay.size[1])


def move(P, moves, size):
    """Where a photo shows the points P: undoes its slide for points on a flat surface."""
    if not moves:
        return P
    P, w = np.array(P, float), size
    at = {"left": -w[0] / 2, "right": w[0] / 2, "far": -w[2] / 2, "door": w[2] / 2,
          "floor": 0.0, "ceiling": w[1]}
    whole = P.copy()
    for side, (turn, shift) in moves.items():
        axis = SIDES[side][0]
        a, b = [k for k in range(3) if k != axis]
        m = np.abs(whole[:, axis] - at[side]) < 0.02
        z = (whole[m, a] + 1j * whole[m, b] - shift) / turn
        P[m, a], P[m, b] = z.real, z.imag
    return P


def _grid(lay, side, px):
    """Evenly spaced points on a wall, in the world of the cameras."""
    axis = SIDES[side][0]
    a, b = [k for k in range(3) if k != axis]
    A, B = np.meshgrid(np.arange(lay.lo[a], lay.hi[a], 1 / px),
                       np.arange(lay.lo[b], lay.hi[b], 1 / px))
    P = np.empty(A.shape + (3,))
    P[..., a], P[..., b], P[..., axis] = A, B, lay.offset(side)
    return P @ lay.R


def _on_plane(rec, i, P, normal):
    """Where points of a wall are in a photo (0 to 1), and which of them it really shows."""
    T, K, d = rec.c2w[i], rec.K[i], rec.depth[i]
    C = (P - T[:3, 3]) @ T[:3, :3]
    z = np.maximum(C[..., 2], 1e-6)
    h, w = d.shape
    u, v = (C[..., 0] / z * K[0, 0] + K[0, 2]) / w, (C[..., 1] / z * K[1, 1] + K[1, 2]) / h
    ok = (C[..., 2] > 0.1) & (u > 0) & (u < 1) & (v > 0) & (v < 1)
    there = d[np.clip(v * h, 0, h - 1).astype(int), np.clip(u * w, 0, w - 1).astype(int)]
    away = np.linalg.norm(P - T[:3, 3], axis=-1)
    ok &= np.abs(there - z) < 0.12 * z + 0.1             # not something in front of the wall
    ok &= np.abs((P - T[:3, 3]) @ normal) > 0.25 * away  # not seen along the wall
    return u, v, ok


def _lay_flat(rec, i, P, normal):
    """Details of one photo on a wall: place on it, description, place in the photo."""
    u, v, ok = _on_plane(rec, i, P, normal)
    if ok.mean() < 0.03:
        return None
    im, w = rec.images[i], rec.depth[i].shape[1]
    grey = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    grey = cv2.GaussianBlur(grey, (0, 0), max(0.5, 0.35 * im.shape[1] / w))
    img = cv2.remap(grey, (u * im.shape[1]).astype(np.float32), (v * im.shape[0]).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = cv2.createCLAHE(2.0, (8, 8)).apply(img)
    mask = cv2.erode(ok.astype(np.uint8), np.ones((9, 9), np.uint8))
    kp, des = cv2.SIFT_create(1200, contrastThreshold=0.02).detectAndCompute(img, mask)
    if des is None or len(kp) < 12:
        return None
    des = np.sqrt(des / (des.sum(1, keepdims=True) + 1e-7)).astype(np.float32)
    at = np.array([k.pt for k in kp])
    x, y = np.round(at).astype(int).T
    return at, des, np.stack([u[y, x], v[y, x]], 1)


def _nearby(p, q, reach, px, tries=200):
    """Matches within reach that agree on one small slide and turn along the wall."""
    apart = np.linalg.norm(p[0][:, None] - q[0][None], axis=2)
    sim = np.where(apart < reach, p[1] @ q[1].T, -1)
    top = np.sort(sim, 1)[:, -2:]
    a = np.arange(len(sim))
    b = sim.argmax(1)
    d1, d2 = np.sqrt(np.maximum(2 - 2 * top[:, 1], 0)), np.sqrt(np.maximum(2 - 2 * top[:, 0], 0))
    ok = (top[:, 1] > 0.6) & (d1 < 0.85 * d2) & (sim.argmax(0)[b] == a)
    a, b = a[ok], b[ok]
    if len(a) < 10:
        return None
    X, Y = p[0][a] @ [1, 1j], q[0][b] @ [1, 1j]          # turning is multiplying
    rng = np.random.default_rng(0)
    best = np.zeros(len(a), bool)
    for _ in range(tries):
        i, j = rng.choice(len(a), 2, replace=False)
        if abs(X[i] - X[j]) < 0.3 * px:
            continue
        t = (Y[i] - Y[j]) / (X[i] - X[j])
        if abs(abs(t) - 1) > 0.12 or abs(np.angle(t)) > 0.2:
            continue
        hit = np.abs((X - X[i]) * t + Y[i] - Y) < 0.04 * px
        if hit.sum() > best.sum():
            best = hit
    if best.sum() < max(10, 0.35 * len(a)):
        return None
    pick = np.where(best)[0]
    if len(pick) > PER_PAIR:
        pick = rng.choice(pick, PER_PAIR, replace=False)
    return a[pick], b[pick]


def _agree(rows, n):
    """One slide per frame that makes all pairs meet. Least squares; pairs that do not fit the
    rest lose their say, and a frame stays near where its camera puts it. Points on a line only
    count across the line: a straight border says nothing about how far to slide along it."""
    s = np.tile([1.0, 0, 0, 0], n)                       # stretch, turn, shift across, shift up
    H0 = np.diag(np.tile([40 / 0.1 ** 2, 40 / 0.1 ** 2, 40, 40], n) * 0.15 ** 2)
    g0 = H0 @ s
    A = []
    for i, j, x, y, d in rows:
        d = np.concatenate([np.ones(len(x)), np.full(len(x), 1j)]) if d is None else d
        x, y = (np.resize(v, len(d)) for v in (x, y))
        part = lambda z: np.stack([(d.conj() * v).real for v in (z, 1j * z, np.ones(len(z)),
                                                                 np.full(len(z), 1j))], 1)
        k = np.r_[4 * i:4 * i + 4, 4 * j:4 * j + 4]
        A.append((k, np.concatenate([part(x), -part(y)], 1)))
    for size in (0.5, 0.2, 0.1, 0.07, 0.07):
        H = H0.copy()
        for k, J in A:
            gap = np.median(np.abs(J @ s[k]))
            H[np.ix_(k, k)] += J.T @ J * min(len(J), 40) / len(J) / (1 + (gap / size) ** 2) ** 2
        s = np.linalg.solve(H, g0)
    a, b = s[0::4] + 1j * s[1::4], s[2::4] + 1j * s[3::4]
    far = (np.abs(b) > SLIDE) | (np.abs(np.abs(a) - 1) > 0.1)
    a[far], b[far] = 1, 0
    return a, b


def _by_detail(rec, lay, side):
    P = _grid(lay, side, DETAIL)
    flat = [_lay_flat(rec, i, P, lay.R[SIDES[side][0]]) for i in range(len(rec.depth))]
    rows = []
    for i in range(len(flat)):
        for j in range(i + 1, len(flat)):
            if flat[i] is None or flat[j] is None:
                continue
            m = _nearby(flat[i], flat[j], SLIDE * DETAIL, DETAIL)
            if m is not None:
                x, y = flat[i][0][m[0]] / DETAIL, flat[j][0][m[1]] / DETAIL
                rows.append((i, j, x @ [1, 1j], y @ [1, 1j], None))
    return rows


def _ceiling_edges(rec, lay):
    """Per photo that shows the ceiling: its edges laid flat on it, where it shows them, and
    their direction."""
    P, flat = _grid(lay, "ceiling", COARSE), {}
    for i, im in enumerate(rec.images):
        u, v, ok = _on_plane(rec, i, P, lay.R[1])
        if ok.mean() < 0.05:
            continue
        g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (0, 0), im.shape[1] / 350)
        g = cv2.remap(g, (u * im.shape[1]).astype(np.float32), (v * im.shape[0]).astype(np.float32),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        g = np.log(g.astype(np.float32) + 10)            # edges count the same in light and shade
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        g = cv2.magnitude(gx, gy)
        g = np.minimum(cv2.GaussianBlur(g, (0, 0), 1.2), np.quantile(g[ok], 0.97))
        flat[i] = g, cv2.erode(ok.astype(np.uint8), np.ones((5, 5), np.uint8)), gx, gy
    return flat


def _by_lines(rec, lay, points=40):
    """A ceiling has few details but long border lines. Slide and turn whole photos of it over
    each other and keep a shift only when it is clearly better than any other."""
    flat = _ceiling_edges(rec, lay)
    rng, rows = np.random.default_rng(0), []
    for i in flat:
        for j in flat:
            M = _slide(flat[i], flat[j], round(SLIDE * COARSE), COARSE) if j > i else None
            if M is None:
                continue
            y, x = np.where(flat[i][1] > 0)
            q = np.column_stack([x, y, np.ones(len(x))]) @ M.T
            h, w = flat[j][1].shape
            k = np.where((q >= 0).all(1) & (q[:, 0] < w - 1) & (q[:, 1] < h - 1))[0]
            k = k[flat[j][1][q[k, 1].astype(int), q[k, 0].astype(int)] > 0]
            edge = flat[i][0][y[k], x[k]].astype(float) ** 2 + 1e-9
            k = rng.choice(k, min(points, len(k)), replace=False, p=edge / edge.sum())
            gx, gy = (f[y[k], x[k]].astype(float) for f in flat[i][2:])
            d = gx + 1j * gy                             # across the line each point is on
            spread, axes = np.linalg.eigh([[gx @ gx, gx @ gy], [gx @ gy, gy @ gy]])
            if spread[0] < 0.25 * spread[1]:             # really just one line, plus noise
                d = np.full(len(k), axes[0, 1] + 1j * axes[1, 1])
            rows.append((i, j, (x[k] + 1j * y[k]) / COARSE, (q[k, 0] + 1j * q[k, 1]) / COARSE,
                         d / np.maximum(np.abs(d), 1e-9)))
    return rows


def _slide(p, q, r, px, turns=np.arange(-10, 10.1, 1.25)):
    """The move (2x3) that lays edge picture p on q, or None if no move clearly wins."""
    H, W = p[0].shape
    size = (H + 2 * r, W + 2 * r)
    F, win = (lambda x: np.fft.rfft2(x, size)), np.r_[0:r + 1, -r:0]
    back = lambda X: np.fft.irfft2(X, size)[np.ix_(win, win)]
    mq = q[1].astype(float)
    Fm, Fq, F2 = F(mq), F(q[0] * mq), F(q[0] ** 2 * mq)
    score, moves = [], []
    for deg in turns:                                    # match quality for every shift at once
        M = cv2.getRotationMatrix2D((W / 2, H / 2), deg, 1)
        m = cv2.warpAffine(p[1], M, (W, H), flags=cv2.INTER_NEAREST).astype(float)
        a = cv2.warpAffine(p[0], M, (W, H)) * m
        cm, ca, c2 = np.conj(F(m)), np.conj(F(a)), np.conj(F(a * a))
        n = np.maximum(back(Fm * cm), 1)
        sa, sq = back(Fm * ca), back(Fq * cm)
        var = (back(Fm * c2) - sa ** 2 / n) * (back(F2 * cm) - sq ** 2 / n)
        score.append(np.where(n > 0.7 * px * px,
                              (back(Fq * ca) - sa * sq / n) / np.sqrt(np.maximum(var, 1e-6)), -1))
        moves.append(M)
    score = np.array(score)
    k, y, x = np.unravel_index(score.argmax(), score.shape)
    # Another shift only competes if it moves the picture across its lines, not along them.
    dy, dx = np.meshgrid(win, win, indexing="ij")
    near = cv2.warpAffine(q[1], np.float32([[1, 0, -win[x]], [0, 1, -win[y]]]), (W, H)) * p[1] > 0
    gx, gy = p[2][near], p[3][near]
    spread, axes = np.linalg.eigh([[gx @ gx, gx @ gy], [gx @ gy, gy @ gy]])
    off = np.stack([dx - win[x], dy - win[y]], -1) @ axes
    if spread[0] < 0.25 * spread[1]:
        off[..., 0] = 0
    other = np.hypot(off[..., 0], off[..., 1]) > 0.12 * px
    if (score[k, y, x] < 0.7 or score[k, y, x] - score[:, other].max() < 0.05
            or abs(turns[k]) == abs(turns).max()):
        return None
    M = moves[k].copy()
    M[:, 2] += win[x], win[y]
    return M
