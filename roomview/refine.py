"""Make all frames agree on where things are (bundle adjustment with depth).

The depth network places each camera to within a few degrees. On shaky phone video that is
enough to draw the same wall three times. Here the same details (a corner of a picture, a
carving on a door) are found in many frames, and the cameras are moved until every detail
lands on one spot in 3D. Each frame's depth may also stretch slightly.

Some things look the same from two sides: a fan with three blades, a ceiling with the same
border all around. So frames that follow each other are lined up first, and frames further apart
may only be matched where that path says they can be.

From different corners of the room the same ceiling border looks too different to recognise. So
once the walls are roughly known, every photo is laid flat on them and matched again there.

When the phone turns quickly, the network can lose the thread: it once put the photos of a door on
the wall next to it. The video itself never loses it. Two photos that share nothing both share
details with the video frames between them, so each photo's step to the next is measured there.
If the network disagrees with that, its cameras are dropped and the path is walked step by step.

Blank walls have no details to match, so a second pass lines up the flat surfaces: a frame
that shows a wall a little behind where most frames put it is moved onto it.

The network also guesses the lens, separately across and up, and on an upright phone video the
two came out 20% apart. Phone pixels are square, so one zoom value is solved for all frames.
"""
from dataclasses import dataclass, replace

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from .layout import RECESS, SIDES, find_layout, surface
from .settle import COARSE, PER_PAIR, _ceiling_edges, _grid, _lay_flat, _nearby, _slide

LONG = 960                 # size used for finding details
ROWS = ("i", "j", "ri", "rj", "di", "dj", "f")    # what is known about each match
NEXT = 3                   # frames this close in the video count as following each other


def refine(rec, progress=lambda msg, frac: None, follow=None, between=None):
    """Returns a corrected Reconstruction, each frame's depth stretch (log), and a report."""
    f0 = float(np.sqrt(np.median(rec.K[:, 0, 0]) * np.median(rec.K[:, 1, 1])))
    # Depth maps are shrunk by slightly different amounts across and up; square pixels hold
    # in the video itself.
    (H, W), (h, w) = rec.images[0].shape[:2], rec.depth[0].shape
    squash = np.sqrt((w / W) / (h / H))
    rec = replace(rec, K=_square(rec.K, f0, squash))
    images, depth, conf, K, c2w = rec.images, rec.depth, rec.conf, rec.K, rec.c2w
    n = len(images)
    progress("Lining up the frames", 0.0)
    alike, even, steps = _Alike([_features(im) for im in images]), np.zeros(n), {}
    if between:
        steps = _steps_between(between, depth, conf, K)
        if not _lost_thread(steps, c2w):
            steps = {}                                   # the network's own cameras will do
    for again in (True, False) if steps else ():
        even = _even(steps, n)
        now = depth * np.exp(even)[:, None, None]
        c2w = _closed(alike, now, conf, K, _walk(steps, rec, even), steps, even)
        if again:                                        # a better zoom makes better steps
            near = _matches(alike, now, conf, K, c2w, lambda m, f: None, NEXT, follow, True)
            f0 *= float(np.exp(np.clip(_solve(near, c2w, n)[2], -0.25, 0.25)))
            K = _square(K, f0, squash)
            rec = replace(rec, K=K)
            steps = _steps_between(between, depth, conf, K)
    walked = bool(steps)
    rec = replace(rec, depth=depth * np.exp(even)[:, None, None], c2w=c2w)
    depth = rec.depth
    if walked:                                           # tiles are counted along this path
        rec = replace(rec, walk=replace(rec))
    near = _matches(alike, depth, conf, K, c2w, lambda m, f: progress(m, 0.2 * f), within=NEXT,
                    follow=follow, walked=walked)
    start = None
    if len(near["i"]) >= 20 * n:
        c2w, _, _, start, _ = _solve(near, c2w, n)
    obs = _matches(alike, depth, conf, K, c2w, lambda m, f: progress(m, 0.2 + 0.8 * f),
                   follow=follow, walked=walked)
    report = {"steps": len(steps), "matches": len(obs["i"]), "pairs": obs["pairs"],
              "zoom_before": f0, "zoom": f0}
    if len(obs["i"]) < 20 * n:                           # too little detail to improve on
        return rec, even, report

    def placed():
        return replace(rec, depth=depth * np.exp(total)[:, None, None], c2w=pose,
                       K=_square(K, f0 * np.exp(g), squash))

    pose, total, g, before, after = _solve(obs, c2w, n)
    out = placed()
    depth0, base, report["placed_again"], slid = rec.depth, even, 0, set()
    if walked:                                           # nothing is far off any more, and the
        report.update(zoom=f0 * float(np.exp(g)),        # steps below could only pull it away
                      before_px=before if start is None else start, after_px=after,
                      max_stretch=float(np.abs(total).max()))
        return out, base + total, report
    for look in (_find_lost, _slide_home):
        found = look(out, alike, _groups(obs, out, n))
        if not found:
            continue
        report["placed_again"] += len(found)             # start over from the better guess
        slid = set(found) if look is _slide_home else slid
        base, f0, c2w = base + total, f0 * float(np.exp(g)), out.c2w.copy()
        for i, (T, stretch) in found.items():
            c2w[i] = T
            base[i] += stretch
        rec = replace(out, depth=depth0 * np.exp(base)[:, None, None], c2w=c2w)
        depth, K = rec.depth, rec.K
        obs = _matches(alike, depth, conf, K, c2w, lambda m, f: progress(m, 1.0), follow=follow)
        pose, total, g, _, after = _solve(obs, c2w, n)
        out = placed()
    extra = _overlaid(out, rec)
    report["flat_pairs"] = extra["pairs"]
    if extra["pairs"]:
        obs = {k: np.concatenate([v, extra[k]]) for k, v in obs.items() if k != "pairs"}
        pose, more, dg, _, after = _solve(_moved(obs, total, g), out.c2w, n)
        total, g = total + more, g + dg
        out = placed()
    for reach in (0.35, 0.2, 0.1):
        flat = _flats(out, reach, slid)
        if flat is None:
            break
        pose, more, dg, _, after = _solve(_moved(obs, total, g), out.c2w, n,
                                          (40 * reach, 4., 4.), flat)
        total, g = total + more, g + dg
        out = placed()
    report.update(zoom=f0 * float(np.exp(g)), before_px=before if start is None else start,
                  after_px=after, max_stretch=float(np.abs(total).max()))
    return out, base + total, report


def _steps_between(between, depth, conf, K, least=12):
    """How the camera moved from each photo to the next, measured through the video frames
    between them: {i: (4x4 pose of photo i+1 seen from photo i, how sure, how much photo i+1's depth
    must stretch to match photo i's, as a log or None)}. Both photos' own depth places the frame
    half way, so nothing here depends on where the network put the cameras."""
    h, w = depth[0].shape
    size, out = np.array([w, h]), {}

    def camera(i, track):
        """Photo i -> the frame half way, and how many details agree."""
        ray, d = _lift(track[:, :2], depth[i], conf[i], K[i])
        ok = d > 0
        if ok.sum() < 12:
            return None
        X, uv = (ray * d[:, None])[ok].astype(float), (track[ok, 2:] * size).astype(float)
        fit, turn, move, hit = cv2.solvePnPRansac(X, uv, K[i], None, iterationsCount=150,
                                                  reprojectionError=3, flags=cv2.SOLVEPNP_SQPNP)
        if not fit or hit is None or len(hit) < 12:
            return None
        hit = hit[:, 0]
        turn, move = cv2.solvePnPRefineLM(X[hit], uv[hit], K[i], None, turn, move)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = cv2.Rodrigues(turn)[0], move[:, 0]
        return len(hit) * len(hit) / len(X), T, uv[hit], (X[hit] @ T[:3, :3].T + T[:3, 3])[:, 2]

    def ratio(a, b):
        """Both photos' details seen side by side in the frame half way are equally far off."""
        gap, k = cKDTree(b[2]).query(a[2], distance_upper_bound=0.02 * h)
        ok = np.isfinite(gap)
        if ok.sum() < 12:
            return None
        q = np.log(a[3][ok] / b[3][k[ok]])
        mid = np.median(q)
        return float(mid) if np.median(np.abs(q - mid)) < 0.08 else None

    for i, ways in enumerate(between[:len(depth) - 1]):
        found = []
        for there, back in ways:
            a = camera(i, there)
            b = a and camera(i + 1, back)
            if b:
                q, T = ratio(a, b), b[1].copy()
                T[:3, 3] *= np.exp(q or 0)
                found.append((min(a[0], b[0]), np.linalg.inv(a[1]) @ T, q))
        if any(f[2] is not None for f in found):
            found = [f for f in found if f[2] is not None]
        found = sorted(found, key=lambda f: -f[0])[:5]
        if not found or found[0][0] < least:
            continue
        # Several frames half way tell the same step; the middle one of the best few is safest.
        T = np.array([f[1] for f in found])
        apart = [sum(_angle(a, b) / 0.1 + np.linalg.norm(a[:3, 3] - b[:3, 3]) / 0.2 for b in T)
                 for a in T]
        k = int(np.argmin(apart))
        out[i] = T[k], min(1.0, found[0][0] / 60), found[k][2]
    return out


def _angle(A, B):
    return np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1))


def _even(steps, n):
    """One depth stretch (log) per photo that makes neighbours agree on how far things are."""
    H, g = np.eye(n) / 0.2 ** 2, np.zeros(n)
    for i, (_, sure, q) in steps.items():
        if q is not None:
            w = sure / 0.04 ** 2
            H[i:i + 2, i:i + 2] += w * np.array([[1, -1], [-1, 1]])
            g[i:i + 2] += w * q * np.array([-1, 1])
    return np.linalg.solve(H, g)


@dataclass
class _Shape:
    """Just what `surface` needs."""
    depth: np.ndarray
    conf: np.ndarray
    K: np.ndarray
    c2w: np.ndarray


def _lost_thread(steps, c2w, off=0.5):
    """Whether the network's cameras turn quite differently from what the video shows."""
    return any(sure > 0.9 and _angle(np.linalg.inv(c2w[i]) @ c2w[i + 1], T) > off
               for i, (T, sure, _) in steps.items())


def _walk(steps, rec, stretch):
    """Cameras that follow the measured steps through the room, without the network's guess.

    Small errors of 47 steps would add up to a bent path. But walls, floor and ceiling stand at
    right angles, and nearly every photo shows two of them. So after each step the photo is
    turned the last few degrees until its own surfaces face along the room's axes, and no error
    is carried on to the next photo."""
    n = len(rec.depth)
    still = replace(rec, c2w=np.tile(np.eye(4), (n, 1, 1)))
    faces = []
    for i in range(n):
        _, N, ok = surface(still, i)
        faces.append(N[2::4, 2::4][ok[2::4, 2::4]])
    first = [_axes(N, np.random.default_rng(i)) for i, N in enumerate(faces)]
    k = int(np.argmax([score for score, _ in first]))
    if first[k][1] is None:
        return rec.c2w
    move = [steps[i][0] if i in steps else np.linalg.inv(rec.c2w[i]) @ rec.c2w[i + 1]
            for i in range(n - 1)]
    R = [None] * n
    R[k] = _squared(faces[k], first[k][1])
    for i in range(k, n - 1):
        R[i + 1] = _squared(faces[i + 1], R[i] @ move[i][:3, :3])
    for i in range(k, 0, -1):
        R[i - 1] = _squared(faces[i - 1], R[i] @ move[i - 1][:3, :3].T)
    pose = np.tile(np.eye(4), (n, 1, 1))
    pose[:, :3, :3] = R
    for i in range(n - 1):
        pose[i + 1, :3, 3] = pose[i, :3, 3] + R[i] @ move[i][:3, 3] * np.exp(stretch[i])
    return pose


def _closed(alike, depth, conf, K, c2w, steps, stretch, least=15):
    """Moves the cameras of a walked path so that things seen again later are in one place.

    A walk around a room ends where it began, but by then small errors have added up to a metre
    or more. The directions are right, so what two photos share tells how far apart they were
    taken: every shared detail must ask for the same shift. And all photos stand in one box: each
    tells how far it is from the ceiling and the walls it sees. Steps, shifts and distances are
    then met together as well as possible, and what fits none of the rest is ignored. The floor
    has no say: from a single photo it cannot be told from the top of a bed."""
    n = len(depth)
    lifted = [_lift(uv, depth[i], conf[i], K[i]) for i, (uv, _) in enumerate(alike.feats)]
    I, J, D, W = [], [], [], []
    for i, (T, sure, _) in steps.items():
        d = c2w[i, :3, :3] @ T[:3, 3] * np.exp(stretch[i])
        I, J, D, W = I + [i], J + [i + 1], D + [d], W + [sure / (0.05 + 0.1 * np.linalg.norm(d))]
    for i in range(n):
        for j in range(i + 2, n):
            if c2w[i, :3, 2] @ c2w[j, :3, 2] < 0.2:
                continue
            ri, di, rj, dj = alike(i, j, lifted)
            ok = (di > 0) & (dj > 0)
            if ok.sum() < least:
                continue
            far = np.maximum(di, dj)[ok]
            shift = ((ri * di[:, None])[ok] @ c2w[i, :3, :3].T
                     - (rj * dj[:, None])[ok] @ c2w[j, :3, :3].T)
            same = np.linalg.norm(shift[:, None] - shift[None], axis=2) < 0.08 + 0.06 * far
            lead = same[same.sum(1).argmax()]
            if lead.sum() < max(least, 0.4 * len(shift)):
                continue
            I, J, D = I + [i], J + [j], D + [np.median(shift[lead], 0)]
            W.append(min(1.0, lead.sum() / 40) / 0.12)
    I, J, D, W = np.array(I), np.array(J), np.array(D), np.array(W)
    up = -c2w[:, :3, 1].mean(0)                          # people hold phones upright
    axis = int(np.abs(up).argmax())
    floor = 2 * axis + int(up[axis] < 0)
    sides = [x for x in _sides(depth, conf, K, c2w) if x[1] != floor]
    out = c2w.copy()
    for axis in range(3):                                # the axes do not need each other
        A = np.zeros((len(I) + len(sides), n + 6))
        d, w0 = np.append(D[:, axis], np.zeros(len(sides))), np.append(W, np.zeros(len(sides)))
        A[np.arange(len(I)), I], A[np.arange(len(I)), J] = -1, 1
        for q, (i, side, away, share) in enumerate(sides, len(I)):
            if side // 2 == axis:                        # the wall is `away` from the camera
                A[q, n + side], A[q, i] = 1, -1
                d[q], w0[q] = away, min(1.0, share / 0.1) / (0.06 + 0.04 * abs(away))
        w = np.ones(len(d))
        for round_ in range(60):
            B = A * (w0 * np.sqrt(w))[:, None]
            x = np.linalg.solve(B.T @ B + 1e-6 * np.eye(n + 6), B.T @ (d * w0 * np.sqrt(w)))
            off = np.abs(A @ x - d) * w0
            # First what does not fit counts less, in the end not at all.
            w = 1 / np.maximum(off, 0.3) if round_ < 30 else 1 / (1 + (off / 2.5) ** 2) ** 2
        out[:, axis, 3] = x[:n]
    return out


def _sides(depth, conf, K, c2w, least=0.03):
    """The outermost surface each photo shows on each side of the room, for cameras that are
    already square to it: rows of (photo, side, distance along the axis, share of the photo)."""
    still = c2w.copy()
    still[:, :3, 3] = 0
    now, out = _Shape(depth, conf, K, still), []
    for i in range(len(depth)):
        P, N, ok = surface(now, i)
        P, N = P[ok], N[ok]
        for side in range(6):
            axis, sign = side // 2, 1 - 2 * (side % 2)
            at = P[N[:, axis] * sign > 0.95, axis]
            at = at[at * sign < 0]                       # it faces the camera
            if len(at) < least * depth[i].size:
                continue
            bins = np.arange(at.min() - 0.1, at.max() + 0.15, 0.05)
            hist = np.convolve(np.histogram(at, bins)[0], np.ones(3), "same")
            good = np.where(hist > max(least * depth[i].size, 0.3 * hist.max()))[0]
            if not len(good):
                continue
            k = good[0] if sign > 0 else good[-1]
            step = -1 if sign < 0 else 1                 # from the outside in, to the first peak
            while 0 <= k + step < len(hist) and hist[k + step] > hist[k]:
                k += step
            near = at[np.abs(at - (bins[k] + bins[k + 1]) / 2) < 0.08]
            out.append((i, side, float(np.median(near)), len(near) / depth[i].size))
    return out


def _axes(N, rng):
    """Three directions at right angles that most surfaces of one photo face: (score, turn)."""
    best = 0.0, None
    if len(N) < 100:
        return best
    for _ in range(300):
        a, b = N[rng.integers(len(N), size=2)]
        b = b - a * (a @ b)
        if np.linalg.norm(b) < 0.8:
            continue
        b /= np.linalg.norm(b)
        R = np.stack([a, b, np.cross(a, b)])
        q = np.abs(N @ R.T)
        c = np.bincount(q.argmax(1)[q.max(1) > 0.99], minlength=3) / len(N)
        if np.sqrt(c).sum() > best[0]:
            best = float(np.sqrt(c).sum()), R
    return best


def _squared(N, guess):
    """Turns a photo until its surfaces face along the room's axes, starting from a guess."""
    R = guess
    if len(N) < 100:
        return R
    for limit in (35, 25, 18, 12, 10, 8, 8, 8):
        q = N @ R.T
        k = np.abs(q).argmax(1)
        lead = q[np.arange(len(q)), k]
        on = np.abs(lead) > np.cos(np.radians(limit))
        if on.mean() < 0.12:                             # hardly a flat surface in view
            return guess
        count = np.bincount(k[on], minlength=3)
        w = 1 / np.sqrt(count[k[on]])                    # a big wall must not drown a small one
        M = (np.eye(3)[k[on]] * (np.sign(lead[on]) * w)[:, None]).T @ N[on] / w.sum()
        U, _, Vt = np.linalg.svd(M + 0.03 * guess)
        R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    return R


def _groups(obs, now, n, near_px=8):
    """Which frames hang together: frames tied by matches that fit share a group number."""
    i, j = obs["i"].astype(int), obs["j"].astype(int)
    R, t = now.c2w[:, :3, :3], now.c2w[:, :3, 3]
    X = np.einsum("nab,nb->na", R[i], obs["ri"] * obs["di"][:, None]) + t[i]
    Y = np.einsum("nba,nb->na", R[j], X - t[j])
    off = np.linalg.norm(Y[:, :2] / np.maximum(Y[:, 2:], 0.05) - obs["rj"][:, :2], axis=1)
    group = np.arange(n)
    for a, b in {*zip(i.tolist(), j.tolist())}:
        m = (i == a) & (j == b)
        if m.sum() >= 12 and np.median(off[m]) * obs["f"][m][0] < near_px:
            group[group == group[b]] = group[a]
    return group


def _find_lost(now, alike, group, least=25):
    """Places frames again that nothing ties to the rest.

    Close up, a plain ceiling tells the network little: it can put such a photo a metre away and
    turned by 70 degrees, too far off for the matching above, which only looks near the first
    guess. Here a loose frame may land anywhere, as long as most of the details it shares with
    a frame of a bigger group agree on the spot. Those details' 3D points come from the other
    frame, so the loose frame's own depth does not matter; it is stretched to fit afterwards.
    Returns {frame: (camera pose, depth stretch as a log)}."""
    feats = alike.feats
    n, found, tried = len(feats), {}, {}
    c2w, group, stretch = now.c2w.copy(), group.copy(), np.zeros(len(feats))
    lifted = [_lift(uv, now.depth[i], now.conf[i], now.K[i]) for i, (uv, _) in enumerate(feats)]

    def place(i, j):
        """Frame i from the 3D points of frame j: (details that agree, pose, stretch) or None."""
        ri, di, rj, dj = alike(i, j, lifted)
        ok = dj > 0
        if ok.sum() < least:
            return None
        X = (rj * (dj * np.exp(stretch[j]))[:, None])[ok] @ c2w[j, :3, :3].T + c2w[j, :3, 3]
        fit, turn, move, hit = cv2.solvePnPRansac(
            X, ri[ok][:, :2].copy(), np.eye(3), None, iterationsCount=300,
            reprojectionError=4 / now.K[i, 0, 0], flags=cv2.SOLVEPNP_SQPNP)
        if not fit or hit is None or len(hit) < max(least, 0.5 * ok.sum()):
            return None
        R, hit = cv2.Rodrigues(turn)[0], hit[:, 0]
        z, own = (X[hit] @ R.T + move[:, 0])[:, 2], di[ok][hit]
        use = (own > 0) & (z > 0)
        if use.sum() < 8:
            return None
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R.T, -R.T @ move[:, 0]
        return len(hit), T, float(np.median(np.log(z[use] / own[use])))

    while True:
        size = np.bincount(group, minlength=n)[group]
        best = None
        for i in np.where(size < size.max())[0]:
            for j in np.where(size > size[i])[0]:
                if i in found or group[i] == group[j]:
                    continue
                key = i, j, j in found                   # j may have moved since the last look
                if key not in tried:
                    tried[key] = place(i, j)
                if tried[key] and (best is None or tried[key][0] > best[0]):
                    best = *tried[key], int(i), int(j)
        if best is None:
            return found
        _, T, s, i, j = best
        found[i], c2w[i], stretch[i], group[i] = (T, s), T, s, group[j]


def _slide_home(now, alike, group, reach=1.0, least=3):
    """Slides a small loose group along the ceiling to where its border lines fit the others.

    For photos that share too few details with the rest to be placed by them. The corner of a
    ceiling border still fits in one place only. A move counts when several pairs of photos ask
    for the same one, and only if it is too far for the matching that follows."""
    lay = find_layout(now)
    if lay.chosen["ceiling"] is None:
        return {}
    size = np.bincount(group, minlength=len(group))
    main = size.argmax()
    if size[main] == len(group):
        return {}
    flat, found = _ceiling_edges(now, lay), {}
    for k in np.where((size > 0) & (np.arange(len(size)) != main))[0]:
        mine = [i for i in flat if group[i] == k]
        if not mine:
            continue
        centre = np.append(np.mean([np.argwhere(flat[i][1] > 0).mean(0)[::-1] for i in mine], 0), 1)
        votes = [(j, M, (M @ centre - centre[:2]) / COARSE) for i in mine for j in flat
                 if group[j] == main
                 and (M := _slide(flat[i], flat[j], round(reach * COARSE), COARSE)) is not None]
        if len(votes) < least:
            continue
        shift = np.array([v[2] for v in votes])
        same = np.linalg.norm(shift[:, None] - shift[None], axis=2) < 0.15
        lead = same.sum(1).argmax()
        with_it = np.where(same[lead])[0]
        if (len(with_it) < max(least, 0.5 * len(votes)) or len({votes[v][0] for v in with_it}) < 2
                or np.linalg.norm(shift[lead]) < 0.3):
            continue
        # The same move for the cameras: a turn about the vertical and a step.
        angle = [np.arctan2(votes[v][1][0, 1], votes[v][1][0, 0]) for v in with_it]
        middle = np.argsort(angle)[len(angle) // 2]
        M, turn = votes[with_it[middle]][1], np.eye(3)
        turn[np.ix_([0, 2], [0, 2])] = M[:, :2]
        corner = lay.lo * [1, 0, 1]
        step = np.array([M[0, 2], 0, M[1, 2]]) / COARSE + corner - turn @ corner
        for i in np.where(group == k)[0]:
            T = now.c2w[i].copy()
            T[:3, :3] = lay.R.T @ turn @ lay.R @ T[:3, :3]
            T[:3, 3] = lay.R.T @ (turn @ (lay.R @ T[:3, 3]) + step)
            found[int(i)] = T, 0.0
    return found


def _moved(obs, total, g):
    """The matches as they look after the stretch and zoom found so far."""
    zoom = np.array([np.exp(-g), np.exp(-g), 1])
    return dict(obs, ri=obs["ri"] * zoom, rj=obs["rj"] * zoom, f=obs["f"] * np.exp(g),
                di=obs["di"] * np.exp(total[obs["i"]]), dj=obs["dj"] * np.exp(total[obs["j"]]))


def _overlaid(now, rec, reach=0.45, px=120):
    """Matches between photos laid flat on the same wall, floor or ceiling.

    From across the room and from below, the same ceiling border looks too different to be
    recognised. Laid flat on the ceiling, both photos show it alike and about in the same place,
    so a detail only has to be compared with what lies within `reach` metres of it."""
    lay = find_layout(now)
    n = len(now.depth)
    rows, pairs = {k: [] for k in ROWS}, 0
    for side, (axis, _) in SIDES.items():
        if lay.chosen[side] is None:
            continue
        P = _grid(lay, side, px)
        flat = [_lay_flat(now, i, P, lay.R[axis]) for i in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if flat[i] is None or flat[j] is None:
                    continue
                m = _nearby(flat[i], flat[j], reach * px, px)
                if m is None:
                    continue
                pairs += _keep(rows, rec, i, j, flat[i][2][m[0]], flat[j][2][m[1]])
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in rows.items()}
    out["pairs"] = pairs
    return out


def _keep(rows, rec, i, j, uvi, uvj) -> int:
    ri, di = _lift(uvi, rec.depth[i], rec.conf[i], rec.K[i])
    rj, dj = _lift(uvj, rec.depth[j], rec.conf[j], rec.K[j])
    ok = (di > 0) & (dj > 0)
    c = int(ok.sum())
    if c < 8:
        return 0
    for name, v in (("i", np.full(c, i)), ("j", np.full(c, j)), ("ri", ri[ok]), ("rj", rj[ok]),
                    ("di", di[ok]), ("dj", dj[ok]), ("f", np.full(c, rec.K[:, 0, 0].mean()))):
        rows[name].append(v)
    return 1


def _square(K, f, squash):
    K = K.copy()
    K[:, 0, 0], K[:, 1, 1] = f * squash, f / squash
    return K


def _flats(rec, reach, slid=(), per=80):
    """Samples of flat surfaces: which frame, where, and the room plane they should lie on.
    A photo in `slid` was placed by its ceiling. The slivers of wall it shows at a steep angle
    are no reason to turn it away from there."""
    lay = find_layout(rec)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(len(rec.depth)):
        P, N, ok = surface(rec, i)
        h, w = ok.shape
        yy, xx = np.where(ok)
        P, N, d = P[ok] @ lay.R.T, N[ok] @ lay.R.T, rec.depth[i][ok]
        ray = np.stack([(xx + 0.5 - rec.K[i][0, 2]) / rec.K[i][0, 0],
                        (yy + 0.5 - rec.K[i][1, 2]) / rec.K[i][1, 1], np.ones(len(xx))], 1)
        for side, (axis, sign) in SIDES.items():
            if i in slid and side not in ("floor", "ceiling"):
                continue
            cands = lay.candidates[side]
            lead = max((c.area for c in cands), default=0)
            strong = [c.offset for c in cands if c.area >= 0.5 * lead]
            wall = lay.offset(side)
            if len(lay.sheets(side)) > 1:                # the nearest layer may be the wrong
                strong = [x for x in strong if abs(x - wall) > RECESS]    # one: details decide
            elif lay.chosen[side] is not None:           # one wall that frames disagree about
                strong = [wall] + [x for x in strong if abs(x - wall) > RECESS]
            if not strong:
                continue
            gap = np.abs(P[:, axis][:, None] - np.array(strong))
            near = gap.argmin(1)
            for k, at in enumerate(strong):
                m = np.where((near == k) & (gap[:, k] < reach) & (N[:, axis] * sign > 0.9))[0]
                if len(m) < 0.02 * h * w:
                    continue
                m = rng.choice(m, per)
                rows.append((np.full(per, i), ray[m], d[m], np.tile(lay.R[axis], (per, 1)),
                             np.full(per, at)))
    return [np.concatenate(c) for c in zip(*rows)] if rows else None


def _features(img):
    h, w = img.shape[:2]
    s = LONG / max(h, w)
    grey = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                        cv2.COLOR_RGB2GRAY)
    grey = cv2.createCLAHE(2.0, (8, 8)).apply(grey)      # brings out detail on plain walls
    kp, des = cv2.SIFT_create(2500, contrastThreshold=0.02).detectAndCompute(grey, None)
    if des is None:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    des = np.sqrt(des / (des.sum(1, keepdims=True) + 1e-7)).astype(np.float32)   # RootSIFT
    return np.array([k.pt for k in kp]) / [grey.shape[1], grey.shape[0]], des


def _lift(uv, depth, conf, K):
    """Camera-space rays (z=1) and depth at relative image positions; depth 0 = unusable."""
    h, w = depth.shape
    x, y = uv[:, 0] * w, uv[:, 1] * h
    xi, yi = np.clip(x.astype(int), 1, w - 2), np.clip(y.astype(int), 1, h - 2)
    patch = np.stack([depth[yi + a, xi + b] for a in (-1, 0, 1) for b in (-1, 0, 1)])
    d = np.median(patch, 0)
    d[np.ptp(patch, 0) > 0.05 * d] = 0                   # on an edge depth is ambiguous
    d[conf[yi, xi] < np.quantile(conf, 0.1)] = 0
    ray = np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones(len(x))], 1)
    return ray, d


def _matches(alike, depth, conf, K, c2w, progress, within=None, follow=None, walked=False):
    n = len(alike.feats)
    rows = {k: [] for k in ROWS}
    pairs = 0
    lifted = [_lift(uv, depth[i], conf[i], K[i]) for i, (uv, _) in enumerate(alike.feats)]
    look = c2w[:, :3, 2]
    todo = [(i, j) for i in range(n) for j in range(i + 1, n)
            if look[i] @ look[j] > 0.2 and (within is None or j - i <= within)]
    for k, (i, j) in enumerate(todo):
        if k % 40 == 0:
            progress("Lining up the frames", k / len(todo))
        seen = [alike(i, j, lifted)]
        if follow is not None and j == i + 1 and len(follow[i]):     # followed through the video
            t = follow[i]
            seen.append((*_lift(t[:, :2], depth[i], conf[i], K[i]),
                         *_lift(t[:, 2:], depth[j], conf[j], K[j])))
        ri, di, rj, dj = (np.concatenate(x) for x in zip(*seen))
        ok = (di > 0) & (dj > 0)
        ri, di, rj, dj = ri[ok], di[ok], rj[ok], dj[ok]
        if len(ri) < 12:
            continue
        keep = _rigid_inliers(ri * di[:, None], rj * dj[:, None], c2w[i], c2w[j],
                              within is not None, walked)
        if keep.sum() < 12:
            continue
        sel = np.where(keep)[0]
        if len(sel) > PER_PAIR:
            sel = np.random.default_rng(k).choice(sel, PER_PAIR, replace=False)
        pairs += 1
        m = len(sel)
        for name, v in (("i", np.full(m, i)), ("j", np.full(m, j)), ("ri", ri[sel]),
                        ("rj", rj[sel]), ("di", di[sel]), ("dj", dj[sel]),
                        ("f", np.full(m, K[:, 0, 0].mean()))):
            rows[name].append(v)
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in rows.items()}
    out["pairs"] = pairs
    return out


class _Alike:
    """Details that look the same in two frames and like nothing else there. What looks alike
    does not depend on where the cameras are, so each pair of frames is compared only once."""

    def __init__(self, feats):
        self.feats, self.known = feats, {}

    def __call__(self, i, j, lifted):
        if (i, j) not in self.known:
            if (j, i) in self.known:
                self.known[i, j] = self.known[j, i][::-1]
            else:
                self.known[i, j] = self._compare(self.feats[i][1], self.feats[j][1])
        a, b = self.known[i, j]
        return lifted[i][0][a], lifted[i][1][a], lifted[j][0][b], lifted[j][1][b]

    @staticmethod
    def _compare(A, B):
        if len(A) < 20 or len(B) < 20:
            return np.zeros(0, int), np.zeros(0, int)
        sim = torch.from_numpy(A) @ torch.from_numpy(B).T
        top, idx = sim.topk(2, dim=1)
        back = sim.argmax(0)
        dist = (2 - 2 * top).clamp(min=1e-9).sqrt()
        good = (dist[:, 0] < 0.8 * dist[:, 1]) & (back[idx[:, 0]] == torch.arange(len(A)))
        a = np.where(good.numpy())[0]
        return a, idx[a, 0].numpy()


def _rigid_inliers(X, Y, Ti, Tj, following=False, walked=False, tries=300):
    """Matches that one rigid move (with a small stretch) explains, near the current guess.
    Between frames that follow each other a small step is always possible too, because the
    network sometimes puts a single camera metres away from its neighbours. After a walk along the
    video the guess is good, and a match half a tile off is a match with the wrong tile."""
    rng = np.random.default_rng(0)
    reach = np.maximum(0.06, 0.05 * np.minimum(X[:, 2], Y[:, 2]))
    guess = np.linalg.inv(Tj) @ Ti
    best = np.zeros(len(X), bool)
    for _ in range(tries):
        s = rng.choice(len(X), 3, replace=False)
        fit = _fit(X[s], Y[s])
        if fit is None:
            continue
        R, t, c = fit
        # Repeating wallpaper and tiles give perfect but wrong matches; stay near the guess.
        turn = np.degrees(np.arccos(np.clip((np.trace(R @ guess[:3, :3].T) - 1) / 2, -1, 1)))
        step = np.linalg.norm(t - guess[:3, 3])
        if walked:
            step, turn = step * 3, turn * 1.5
        elif following:
            step = min(step, np.linalg.norm(t))
        if turn > (45 if following else 25) or not 0.75 < c < 1.33 or step > 1.0:
            continue
        hit = np.linalg.norm(c * X @ R.T + t - Y, axis=1) < reach
        if hit.sum() > best.sum():
            best = hit
    return best


def _fit(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    a, b = X - mx, Y - my
    var = (a ** 2).sum()
    if var < 0.02:
        return None
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    c = (S * np.diag(D)).sum() / var
    return R, my - c * R @ mx, c


def _rot(w):
    """Rotation matrix for a small rotation vector (exact, and smooth at zero)."""
    th2 = (w * w).sum() + 1e-12
    th = th2.sqrt()
    O = torch.zeros((), dtype=w.dtype)
    W = torch.stack([torch.stack([O, -w[2], w[1]]), torch.stack([w[2], O, -w[0]]),
                     torch.stack([-w[1], w[0], O])])
    return torch.eye(3, dtype=w.dtype) + torch.sin(th) / th * W + (1 - torch.cos(th)) / th2 * W @ W


def _solve(obs, c2w, n, rounds=(60., 30., 15., 8., 5., 4., 4., 4.), flat=None):
    """Gauss-Newton over 7 numbers per frame (turn, move, stretch) and one zoom for all. The
    scale of what counts as a good match shrinks each round, so wrong matches lose their pull."""
    T = lambda x: torch.as_tensor(x, dtype=torch.float64)
    I, J = torch.as_tensor(obs["i"]).long(), torch.as_tensor(obs["j"]).long()
    ri, rj, di, dj, f = (T(obs[k]) for k in ("ri", "rj", "di", "dj", "f"))
    R, t, s = T(c2w[:, :3, :3]).clone(), T(c2w[:, :3, 3]).clone(), torch.zeros(n, dtype=torch.float64)
    R0, t0 = R.clone(), t.clone()
    z = torch.zeros((), dtype=torch.float64)             # log change of the zoom

    def bend(ray, zoom):
        return torch.cat([ray[:2] * torch.exp(-zoom), ray[2:]])

    def one(p, Ri, Ti, si, Rj, Tj, sj, ri, rj, di, dj, f):
        """Pixel error both ways, and disagreement in depth (4% counts like 2 pixels)."""
        Ri, Rj = Ri @ _rot(p[:3]), Rj @ _rot(p[7:10])
        zi, zj = di * torch.exp(si + p[6]), dj * torch.exp(sj + p[13])
        zoom = z + p[14]
        Xi, Xj = Ri @ (bend(ri, zoom) * zi) + Ti + p[3:6], Rj @ (bend(rj, zoom) * zj) + Tj + p[10:13]
        a, b = Rj.T @ (Xi - Tj - p[10:13]), Ri.T @ (Xj - Ti - p[3:6])
        za, zb = a[2].clamp(min=0.05), b[2].clamp(min=0.05)
        return torch.cat([f * (a[:2] / za * torch.exp(zoom) - rj[:2]),
                          f * (b[:2] / zb * torch.exp(zoom) - ri[:2]),
                          (50 * torch.log(za / zj))[None], (50 * torch.log(zb / zi))[None]])

    # Neighbours in time keep roughly the move the network saw, which carries blank walls.
    A = torch.arange(n - 1)
    dR0 = R0[A].transpose(1, 2) @ R0[A + 1]
    dt0 = (R0[A].transpose(1, 2) @ (t0[A + 1] - t0[A])[:, :, None])[:, :, 0]

    def chain(p, Ra, Ta, Rb, Tb, dR, dt):
        Ra, Rb = Ra @ _rot(p[:3]), Rb @ _rot(p[7:10])
        E = dR.T @ Ra.T @ Rb
        turn = torch.stack([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / 2
        move = Ra.T @ (Tb + p[10:13] - Ta - p[3:6]) - dt
        return torch.cat([turn / 0.05, move / 0.10])     # about 3 degrees and 10 cm

    def off_plane(p, Ra, Ta, sa, ray, d, normal, at):
        """2 cm off the wall counts like 1 pixel."""
        X = Ra @ _rot(p[:3]) @ (bend(ray, z + p[14]) * d * torch.exp(sa + p[6])) + Ta + p[3:6]
        return ((normal @ X - at) / 0.02)[None]

    if flat is not None:
        F = torch.as_tensor(flat[0]).long()
        fargs = [T(x) for x in flat[1:]]

    zero = torch.zeros(15, dtype=torch.float64)
    jac = lambda fn, k: torch.func.vmap(torch.func.jacfwd(fn), in_dims=(None,) + (0,) * k)
    val = lambda fn, k: torch.func.vmap(fn, in_dims=(None,) + (0,) * k)
    first = last = None
    for size in rounds:
        for _ in range(4):
            args = (R[I], t[I], s[I], R[J], t[J], s[J], ri, rj, di, dj, f)
            r = val(one, 11)(zero, *args)
            err = r[:, :4].reshape(-1, 2, 2).norm(dim=-1).mean(1)
            last = float(err.median())
            first = last if first is None else first
            w = 1 / (1 + (r ** 2).sum(1) / size ** 2) ** 2          # Geman-McClure
            H = torch.zeros(7 * n + 1, 7 * n + 1, dtype=torch.float64)
            g = torch.zeros(7 * n + 1, dtype=torch.float64)
            Jm = jac(one, 11)(zero, *args)
            _add(H, g, Jm, r, w / 4, I, J)
            cargs = (R[A], t[A], R[A + 1], t[A + 1], dR0, dt0)
            r = val(chain, 6)(zero, *cargs)                  # may be plain wrong for one camera
            _add(H, g, jac(chain, 6)(zero, *cargs), r, 4 / (1 + (r ** 2).sum(1) / 36) ** 2, A, A + 1)
            if flat is not None:
                pargs = (R[F], t[F], s[F], *fargs)
                r = val(off_plane, 7)(zero, *pargs)
                w = 1 / (1 + (r ** 2).sum(1) / size ** 2) ** 2
                Jm = jac(off_plane, 7)(zero, *pargs)
                _add(H, g, Jm, r, w, F, (F + 1) % n)      # second half of Jm is zero
            k = torch.arange(n) * 7 + 6                  # stretch stays near zero
            H[k, k] += 1 / 0.05 ** 2
            g[k] += s / 0.05 ** 2
            H += 1e-3 * torch.eye(7 * n + 1, dtype=torch.float64) * H.diagonal()[:-1].mean()
            if flat is None:                             # else the walls hold everything
                H[torch.arange(6), torch.arange(6)] += 1e9   # the first camera is the anchor
            step = -torch.linalg.solve(H, g)
            step *= min(1.0, 0.3 / float(step.abs().max() + 1e-9))
            z = z + step[-1]
            step = step[:-1].reshape(n, 7)
            R = R @ torch.stack([_rot(x) for x in step[:, :3]])
            t, s = t + step[:, 3:6], s + step[:, 6]
            if float(step.abs().max()) < 1e-4:
                break
    pose = np.tile(np.eye(4), (n, 1, 1))
    pose[:, :3, :3], pose[:, :3, 3] = R.numpy(), t.numpy()
    return pose, s.numpy(), float(z), first, last


def _add(H, g, Jm, r, w, I, J):
    """Sum each residual's 14x14 block into the full system."""
    n = H.shape[0] // 7                                  # the last row is the shared zoom
    JtJ = torch.einsum("mra,m,mrb->mab", Jm, w, Jm)
    Jtr = torch.einsum("mra,m,mr->ma", Jm, w, r)
    B = torch.zeros(n * n, 7, 7, dtype=H.dtype)
    b = torch.zeros(n, 7, dtype=H.dtype)
    for x, sx in ((I, slice(0, 7)), (J, slice(7, 14))):
        b.index_add_(0, x, Jtr[:, sx])
        for y, sy in ((I, slice(0, 7)), (J, slice(7, 14))):
            B.index_add_(0, x * n + y, JtJ[:, sx, sy])
    c = torch.zeros(n, 7, dtype=H.dtype)
    c.index_add_(0, I, JtJ[:, :7, 14])
    c.index_add_(0, J, JtJ[:, 7:14, 14])
    H[:-1, :-1] += B.reshape(n, n, 7, 7).permute(0, 2, 1, 3).reshape(7 * n, 7 * n)
    H[:-1, -1] += c.reshape(-1)
    H[-1, :-1] += c.reshape(-1)
    H[-1, -1] += JtJ[:, 14, 14].sum()
    g[:-1] += b.reshape(-1)
    g[-1] += Jtr[:, 14].sum()
