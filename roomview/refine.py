"""Make all frames agree on where things are (bundle adjustment with depth).

The depth network places each camera to within a few degrees. On shaky phone video that is
enough to draw the same wall three times. Here the same details (a corner of a picture, a
carving on a door) are found in many frames, and the cameras are moved until every detail
lands on one spot in 3D. Each frame's depth may also stretch slightly.

Blank walls have no details to match, so a second pass lines up the flat surfaces: a frame
that shows a wall a little behind where most frames put it is moved onto it.

The network also guesses the lens, separately across and up, and on an upright phone video the
two came out 20% apart. Phone pixels are square, so one zoom value is solved for all frames.
"""
from dataclasses import replace

import cv2
import numpy as np
import torch

from .layout import SIDES, find_layout, surface

LONG = 960                 # size used for finding details
PER_PAIR = 60


def refine(rec, progress=lambda msg, frac: None):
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
    feats = [_features(im) for im in images]
    obs = _matches(feats, depth, conf, K, c2w, progress)
    report = {"matches": len(obs["i"]), "pairs": obs["pairs"], "zoom_before": f0, "zoom": f0}
    if len(obs["i"]) < 20 * n:                           # too little detail to improve on
        return rec, np.zeros(n), report
    pose, total, g, before, after = _solve(obs, c2w, n)
    out = replace(rec, depth=depth * np.exp(total)[:, None, None], c2w=pose, K=_square(K, f0 * np.exp(g), squash))
    for reach in (0.35, 0.2, 0.1):
        flat = _flats(out, reach)
        if flat is None:
            break
        zoom = np.array([np.exp(-g), np.exp(-g), 1])
        now = dict(obs, ri=obs["ri"] * zoom, rj=obs["rj"] * zoom, f=obs["f"] * np.exp(g), di=obs["di"] * np.exp(total[obs["i"]]), dj=obs["dj"] * np.exp(total[obs["j"]]))
        pose, more, dg, _, after = _solve(now, out.c2w, n, (40 * reach, 4., 4.), flat)
        total, g = total + more, g + dg
        out = replace(rec, depth=depth * np.exp(total)[:, None, None], c2w=pose, K=_square(K, f0 * np.exp(g), squash))
    report.update(zoom=f0 * float(np.exp(g)), before_px=before, after_px=after, max_stretch=float(np.abs(total).max()))
    return out, total, report


def _square(K, f, squash):
    K = K.copy()
    K[:, 0, 0], K[:, 1, 1] = f * squash, f / squash
    return K


def _flats(rec, reach, per=80):
    """Samples of flat surfaces: which frame, where, and the room plane they should lie on."""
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
            cands = lay.candidates[side]
            strong = [c.offset for c in cands if c.area >= 0.5 * max(k.area for k in cands)]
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


def _matches(feats, depth, conf, K, c2w, progress):
    n = len(feats)
    rows = {k: [] for k in ("i", "j", "ri", "rj", "di", "dj", "f")}
    pairs = 0
    lifted = [_lift(uv, depth[i], conf[i], K[i]) for i, (uv, _) in enumerate(feats)]
    look = c2w[:, :3, 2]
    todo = [(i, j) for i in range(n) for j in range(i + 1, n) if look[i] @ look[j] > 0.2]
    for k, (i, j) in enumerate(todo):
        if k % 40 == 0:
            progress("Lining up the frames", k / len(todo))
        A, B = feats[i][1], feats[j][1]
        if len(A) < 20 or len(B) < 20:
            continue
        sim = torch.from_numpy(A) @ torch.from_numpy(B).T
        top, idx = sim.topk(2, dim=1)
        back = sim.argmax(0)
        dist = (2 - 2 * top).clamp(min=1e-9).sqrt()
        good = (dist[:, 0] < 0.8 * dist[:, 1]) & (back[idx[:, 0]] == torch.arange(len(A)))
        a = np.where(good.numpy())[0]
        b = idx[a, 0].numpy()
        ok = (lifted[i][1][a] > 0) & (lifted[j][1][b] > 0)
        a, b = a[ok], b[ok]
        if len(a) < 12:
            continue
        ri, di, rj, dj = lifted[i][0][a], lifted[i][1][a], lifted[j][0][b], lifted[j][1][b]
        keep = _rigid_inliers(ri * di[:, None], rj * dj[:, None], c2w[i], c2w[j])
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


def _rigid_inliers(X, Y, Ti, Tj, tries=300):
    """Matches that one rigid move (with a small stretch) explains, near the network's guess."""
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
        if turn > 25 or not 0.75 < c < 1.33 or np.linalg.norm(t - guess[:3, 3]) > 1.0:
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
    """Gauss-Newton over 7 numbers per frame (turn, move, stretch) and one zoom for all. The scale of what counts as
    a good match shrinks each round, so wrong matches lose their pull."""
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
            _add(H, g, jac(chain, 6)(zero, *cargs), val(chain, 6)(zero, *cargs),
                 torch.full((n - 1,), 4.0, dtype=torch.float64), A, A + 1)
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
