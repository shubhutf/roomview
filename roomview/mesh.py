"""Depth maps + layout -> one clean mesh textured with the original video frames.

0. Each frame's depth is slightly wavy. Where it shows a wall, floor or ceiling, put it exactly
   on that plane; ignore pixels on the outline of objects, where depth is a blur of both sides.
   Ceiling fans are set aside.
1. Fuse all depth maps into a signed-distance grid and take its surface (averages out noise).
2. Snap everything within a few cm of a wall/floor/ceiling onto that plane, so walls are flat,
   and drop what lies outside the room.
   Then add the ceiling fans, each from the one frame that saw it best: averaging frames on
   a 3 cm grid tears thin blades to pieces.
3. Put a flat backing behind each surface, so windows, doorways and glass show the video
   instead of a hole.
4. Give every triangle the video frame that saw it best, so it keeps photo sharpness.
"""
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from .layout import SIDES, Layout, surface
from .reconstruct import Reconstruction

SNAP = 0.07            # metres
MAX_VOXELS = 7_000_000
TARGET_FACES = 140_000


@dataclass
class RoomMesh:
    """Room coordinates: metres (unscaled), floor at y=0, room centre at x=z=0."""
    verts: np.ndarray
    faces: np.ndarray
    label: np.ndarray        # per face: index of the frame that textures it, -1 = none
    uv: np.ndarray           # per face corner: F,3,2 in [0,1], v down
    textures: list[np.ndarray]
    wall_colour: dict[str, list[int]]


def room_cameras(rec: Reconstruction, lay: Layout) -> np.ndarray:
    """Camera-to-room matrices, with the room's floor centre at the origin."""
    T = np.eye(4)
    T[:3, :3] = lay.R
    centre = (lay.lo + lay.hi) / 2
    centre[1] = lay.lo[1]
    T[:3, 3] = -centre
    return T @ rec.c2w


def _project(P, c2r, K, depth):
    """Pixel position, camera depth and depth-map value for room points in one frame."""
    R, t = c2r[:3, :3], c2r[:3, 3]
    C = (P - t.astype(P.dtype)) @ R.astype(P.dtype)
    z = C[:, 2]
    safe = np.where(z > 0.05, z, 1.0)
    u = C[:, 0] / safe * K[0, 0] + K[0, 2]
    v = C[:, 1] / safe * K[1, 1] + K[1, 2]
    h, w = depth.shape
    ok = (z > 0.05) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
    d = np.zeros_like(z)
    d[ok] = depth[v[ok].astype(int), u[ok].astype(int)]
    return u, v, z, d, ok


def _narrow(depth, f, width=0.3, step=0.15):
    """Pixels of things narrower than `width` metres with empty space behind them."""
    size = int(np.clip(width * f / np.median(depth), 9, 81)) | 1
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    e = 4                                                 # depth is unreliable at the picture edge
    d = np.pad(depth[e:-e, e:-e], e, mode="edge").astype(np.float32)
    gap = cv2.morphologyEx(d, cv2.MORPH_CLOSE, disc, borderType=cv2.BORDER_REPLICATE) - d
    m = (gap > 0.4 * step).astype(np.uint8)
    box = np.ones((3, 3), np.uint8)
    jump = cv2.dilate(d, box) - cv2.erode(d, box) > 0.03 * d
    n, comp, stats, _ = cv2.connectedComponentsWithStats(m)
    rim = (m > 0) & (cv2.erode(m, box, borderType=cv2.BORDER_REPLICATE) == 0)
    frame = np.ones(d.shape, bool)
    frame[1:-1, 1:-1] = False
    out = np.zeros(d.shape, bool)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 100:
            continue
        here = comp == k
        edge = rim & here
        # The corner of a wardrobe is also nearer than its surroundings, but has no gap all
        # around it. Something cut off by the picture edge may just as well be wide.
        if (gap[here].max() > step and jump[edge].mean() > 0.7
                and (frame & here).sum() < 0.25 * edge.sum()):
            out |= here
    return out


def _fans(depth, K, c2r, height):
    """Ceiling fans: for each frame that shows one, its pixels and their place in the room.

    A fan is level, but the depth in one photo often tilts it. So its points are moved along
    their lines of sight onto one horizontal plane, shared by all frames that show the fan."""
    parts = []
    for i in range(len(c2r)):
        n, comp = cv2.connectedComponents(_narrow(depth[i], K[i][0, 0]).astype(np.uint8))
        for k in range(1, n):
            v, u = np.nonzero(comp == k)
            z = depth[i][v, u]
            C = np.stack([(u + 0.5 - K[i][0, 2]) / K[i][0, 0] * z,
                          (v + 0.5 - K[i][1, 2]) / K[i][1, 1] * z, z], 1)
            P = C @ c2r[i][:3, :3].T + c2r[i][:3, 3]
            ray = P - c2r[i][:3, 3]
            steep = (ray[:, 1] > 0.15 * np.linalg.norm(ray, axis=1)).all()
            lo, hi = np.percentile(P, [3, 97], axis=0)
            if steep and lo[1] > 0.55 * height:                      # seen from below, up high
                wide = max(hi[0] - lo[0], hi[2] - lo[2])
                parts.append(dict(i=i, v=v, u=u, P=P, ray=ray, eye=c2r[i][:3, 3],
                                  mid=np.median(P, axis=0), wide=wide,
                                  whole=wide > 0.7 and wide > 1.5 * (hi[1] - lo[1])))
    fans = []
    for p in sorted(parts, key=lambda p: -p["wide"]):
        near = [f for f in fans if np.hypot(*(f[0]["mid"] - p["mid"])[[0, 2]]) < 0.8]
        if near:
            near[0].append(p)                                       # maybe just a blade tip
        elif p["whole"]:
            fans.append([p])
    for fan in fans:
        y = np.median(np.concatenate([p["P"][:, 1] for p in fan if p["whole"]]))
        for p in fan:
            p["P"] = p["eye"] + p["ray"] * ((y - p["eye"][1]) / p["ray"][:, 1])[:, None]
    return [p for fan in fans for p in fan]


def _sheets(parts, shape, min_px=100):
    """Triangles straight from the pixels of the frame that saw most of a fan; other frames
    only add what that one missed."""
    V, F, L, n = [np.zeros((0, 3))], [np.zeros((0, 3), int)], [np.zeros(0, int)], 0
    left = [np.ones(len(p["P"]), bool) for p in parts]
    while parts:
        k = int(np.argmax([m.sum() for m in left]))
        if left[k].sum() < min_px:
            break
        p, m = parts[k], left[k].copy()
        P = p["P"][m]
        idx = np.full(shape, -1)
        idx[p["v"][m], p["u"][m]] = np.arange(len(P))
        a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
        f = np.concatenate([np.stack(t, -1).reshape(-1, 3) for t in ((a, b, c), (a, c, d))])
        f = f[(f >= 0).all(1)]
        V.append(P)
        F.append(f + n)
        L.append(np.full(len(f), p["i"]))
        n += len(P)
        tree = cKDTree(P)
        for j, q in enumerate(parts):
            if left[j].any():
                left[j][left[j]] = tree.query(q["P"][left[j]])[0] > 0.012
        left[k][:] = False
    return np.concatenate(V), np.concatenate(F), np.concatenate(L)


def _flatten(rec, lay, narrow, reach=0.16):
    """Depth with walls made flat (for painting), and the same without object outlines
    (for building the surface; 0 = ignore)."""
    painted, solid = rec.depth.copy(), rec.depth.copy()
    for i, d in enumerate(rec.depth):
        P, N, _ = surface(rec, i)
        P, N = P @ lay.R.T, N @ lay.R.T
        eye = lay.R @ rec.c2w[i, :3, 3]
        gap = np.full(d.shape, reach)
        for side, (axis, sign) in SIDES.items():
            at = lay.offset(side)
            off = np.abs(P[..., axis] - at)
            run = P[..., axis] - eye[axis]
            m = (off < gap) & (N[..., axis] * sign > 0.85) & (np.abs(run) > 0.1) & ~narrow[i]
            painted[i][m] = d[m] * ((at - eye[axis]) / run[m])
            gap[m] = off[m]
        box = np.ones((3, 3), np.uint8)
        jump = cv2.dilate(painted[i], box) - cv2.erode(painted[i], box)
        solid[i] = np.where(jump > 0.08 * painted[i], 0, painted[i])
    return painted, solid


def _fuse(rec, c2r, half, height):
    pad = 0.12
    lo = np.array([-half[0] - pad, -pad, -half[1] - pad])
    span = np.array([half[0] * 2 + 2 * pad, height + 2 * pad, half[1] * 2 + 2 * pad])
    vox = max(0.025, float((span.prod() / MAX_VOXELS) ** (1 / 3)))
    dims = np.ceil(span / vox).astype(int)
    trunc = 4 * vox
    tsdf = np.zeros(dims.prod(), np.float32)
    weight = np.zeros(dims.prod(), np.float32)
    plane = dims[1] * dims[2]
    gy, gz = np.meshgrid(np.arange(dims[1]), np.arange(dims[2]), indexing="ij")
    step = max(1, 1_500_000 // plane)
    for x0 in range(0, dims[0], step):
        xs = np.arange(x0, min(x0 + step, dims[0]))
        P = np.empty((len(xs) * plane, 3), np.float32)
        P[:, 0] = np.repeat(xs, plane) * vox + lo[0]
        P[:, 1] = np.tile(gy.ravel(), len(xs)) * vox + lo[1]
        P[:, 2] = np.tile(gz.ravel(), len(xs)) * vox + lo[2]
        s = slice(x0 * plane, x0 * plane + len(P))
        for i in range(len(c2r)):
            u, v, z, d, ok = _project(P, c2r[i], rec.K[i], rec.depth[i])
            sdf = d - z
            ok &= (sdf > -trunc) & (d > 0)
            if not ok.any():
                continue
            w = np.zeros_like(z)
            w[ok] = 1.0 / np.maximum(z[ok], 0.5) ** 2          # near views are more precise
            tsdf[s] += w * np.clip(sdf / trunc, -1, 1)
            weight[s] += w
    seen = weight > 0
    tsdf[seen] /= weight[seen]
    tsdf[~seen] = 1.0
    return tsdf.reshape(dims), seen.reshape(dims), lo, vox


def _surface(tsdf, seen, lo, vox):
    verts, faces, _, _ = marching_cubes(tsdf, 0.0, mask=seen)
    # Drop triangles that touch never-observed voxels; they are just the edge of the data.
    idx = np.clip(np.round(verts).astype(int), 0, np.array(tsdf.shape) - 1)
    ok = seen[idx[:, 0], idx[:, 1], idx[:, 2]]
    faces = faces[ok[faces].all(1)]
    return verts * vox + lo, faces


def _tidy(verts, faces, min_faces=250):
    """Remove small floating islands, then simplify."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(verts)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    _, comp = connected_components(coo_matrix((np.ones(len(e)), e.T), (n, n)), directed=False)
    size = np.bincount(comp[faces[:, 0]], minlength=comp.max() + 1)
    faces = faces[size[comp[faces[:, 0]]] >= min_faces]
    if len(faces) > TARGET_FACES:
        import fast_simplification
        verts, faces = fast_simplification.simplify(
            verts.astype(np.float32), faces.astype(np.int32),
            target_reduction=1 - TARGET_FACES / len(faces))
    used, inv = np.unique(faces, return_inverse=True)
    return np.asarray(verts, np.float64)[used], inv.reshape(-1, 3)


def _snap(verts, half, height):
    planes = [(0, -half[0]), (0, half[0]), (2, -half[1]), (2, half[1]), (1, 0.0), (1, height)]
    for axis, at in planes:
        near = np.abs(verts[:, axis] - at) < SNAP
        verts[near, axis] = at
    return verts


def _drop_outside(verts, faces, half, height):
    lo = np.array([-half[0], 0, -half[1]]) - 1e-6
    hi = np.array([half[0], height, half[1]]) + 1e-6
    ok = ((verts >= lo) & (verts <= hi)).all(1)
    return faces[ok[faces].all(1)]


def _backing(half, height, cell=0.08, gap=0.012):
    """Six flat grids just outside the room's surfaces."""
    V, F, n = [], [], 0
    box = {0: (-half[0], half[0]), 1: (0.0, height), 2: (-half[1], half[1])}
    for axis in range(3):
        a, b = [k for k in range(3) if k != axis]
        ga, gb = (np.linspace(*box[k], max(2, int(np.ceil(np.ptp(box[k]) / cell)) + 1))
                  for k in (a, b))
        A, B = np.meshgrid(ga, gb, indexing="ij")
        idx = np.arange(A.size).reshape(A.shape)
        q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        for at, out in ((box[axis][0], -gap), (box[axis][1], gap)):
            P = np.empty((A.size, 3))
            P[:, axis], P[:, a], P[:, b] = at + out, A.ravel(), B.ravel()
            V.append(P)
            F.append(np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]) + n)
            n += len(P)
    return np.concatenate(V), np.concatenate(F)


def _label_faces(verts, faces, rec, c2r, sharp, see_through=False, slack=0.06):
    """Best frame per triangle, preferring the same frame as its neighbours (fewer seams)."""
    tri = verts[faces]
    centre = tri.mean(1)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    F, M = len(faces), len(c2r)
    score = np.zeros((F, M), np.float32)
    for i in range(M):
        h, w = rec.depth[i].shape
        u, v, z, d, ok = _project(centre, c2r[i], rec.K[i], rec.depth[i])
        for k in range(3):                               # all corners must be in the picture
            uu, vv, _, _, inside = _project(tri[:, k], c2r[i], rec.K[i], rec.depth[i])
            ok &= inside
        close = np.maximum(slack, slack * 0.67 * z)              # not hidden behind something
        ok &= (d > z - close) if see_through else (np.abs(d - z) < close)
        ray = c2r[i][:3, 3] - centre
        facing = np.abs((n * ray).sum(1)) / (np.linalg.norm(ray, axis=1) + 1e-9)
        edge = np.minimum.reduce([u / w, v / h, 1 - u / w, 1 - v / h]).clip(0, 0.12) / 0.12
        s = facing / np.maximum(z, 0.6) * (0.3 + 0.7 * edge) * sharp[i]
        score[:, i] = np.where(ok & (facing > 0.12), s, 0)
    best = score.max(1)
    valid = score > 0
    label = np.where(best > 0, score.argmax(1), -1)

    # Neighbouring triangles share an edge.
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    owner = np.tile(np.arange(F), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, owner = e[order], owner[order]
    same = (e[1:] == e[:-1]).all(1)
    a, b = owner[:-1][same], owner[1:][same]
    unary = score / np.maximum(best, 1e-9)[:, None]
    for _ in range(25):
        votes = np.zeros((F, M), np.float32)
        for p, q in ((a, b), (b, a)):
            m = label[q] >= 0
            np.add.at(votes, (p[m], label[q][m]), 1.0)
        total = np.where(valid, unary + 0.6 * votes, -1)
        new = np.where(best > 0, total.argmax(1), -1)
        if (new != label).mean() < 0.001:
            break
        label = new
    return label, score


def _even_exposure(verts, rec, c2r, textures):
    """Phones change exposure while panning; find one gain per frame that evens it out."""
    rng = np.random.default_rng(0)
    P = verts[rng.choice(len(verts), min(6000, len(verts)), replace=False)]
    M = len(c2r)
    col = np.full((len(P), M, 3), np.nan)
    for i in range(M):
        h, w = rec.depth[i].shape
        u, v, z, d, ok = _project(P, c2r[i], rec.K[i], rec.depth[i])
        ok &= np.abs(d - z) < 0.05
        blur = cv2.GaussianBlur(textures[i], (0, 0), 4)
        H, W = blur.shape[:2]
        x = np.clip(u[ok] / w * W, 0, W - 1).astype(int)
        y = np.clip(v[ok] / h * H, 0, H - 1).astype(int)
        c = blur[y, x].astype(float)
        c[(c.min(1) < 12) | (c.max(1) > 245)] = np.nan
        col[ok, i] = np.log(c)
    gains = np.zeros((M, 3))
    for ch in range(3):
        L = col[:, :, ch]
        g = np.zeros(M)
        for _ in range(30):
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    mean = np.nanmean(L + g, 1, keepdims=True)
                    step = np.nanmedian(mean - (L + g), 0)
            g += np.where(np.isfinite(step), step, 0) * 0.8
            g -= g.mean()
        gains[:, ch] = np.clip(g, -0.5, 0.5)
    # Brightness may change a lot between frames, colour hardly at all.
    level = gains.mean(1, keepdims=True)
    gains = np.exp(level + np.clip(gains - level, -0.03, 0.03))
    return [np.clip(t * gains[i], 0, 255).astype(np.uint8) for i, t in enumerate(textures)]


def build_mesh(rec: Reconstruction, lay: Layout, sharpness=None,
               progress=lambda msg, frac: None) -> RoomMesh:
    c2r = room_cameras(rec, lay)
    w, height, d = lay.size
    half = (w / 2, d / 2)
    progress("Building the 3D surface", 0.1)
    fans = _fans(rec.depth, rec.K, c2r, height)
    narrow = np.zeros(rec.depth.shape, bool)
    for p in fans:
        narrow[p["i"], p["v"], p["u"]] = True
    flat, solid = _flatten(rec, lay, narrow)
    # Neither shape nor paint of anything else may come from a fan or its blurred outline.
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for i, m in enumerate(narrow):
        m = cv2.dilate(m.astype(np.uint8), grow) > 0
        flat[i][m] = solid[i][m] = 0
    rec = replace(rec, depth=flat)
    verts, faces = _tidy(*_surface(*_fuse(replace(rec, depth=solid), c2r, half, height)))
    verts = _snap(verts, half, height)
    faces = _drop_outside(verts, faces, half, height)
    area = np.linalg.norm(np.cross(verts[faces[:, 1]] - verts[faces[:, 0]],
                                   verts[faces[:, 2]] - verts[faces[:, 0]]), axis=1)
    faces = faces[area > 1e-8]

    progress("Painting it with your video", 0.6)
    M = len(c2r)
    sharp = np.ones(M) if sharpness is None else np.asarray(sharpness, float)
    sharp = np.clip(sharp / (np.median(sharp) + 1e-9), 0.4, 1.2)
    label, _ = _label_faces(verts, faces, rec, c2r, sharp)
    bare = label < 0                                     # be less strict where nothing fitted
    if bare.any():
        label[bare] = _label_faces(verts, faces[bare], rec, c2r, sharp, slack=0.15)[0]
    back_v, back_f = _backing(half, height)
    back_l, _ = _label_faces(back_v, back_f, rec, c2r, sharp, see_through=True)
    keep = back_l >= 0                                   # the rest was never filmed
    thin_v, thin_f, thin_l = _sheets(fans, rec.depth.shape[1:])
    faces = np.concatenate([faces, back_f[keep] + len(verts), thin_f + len(verts) + len(back_v)])
    label = np.concatenate([label, back_l[keep], thin_l])
    verts = np.concatenate([verts, back_v, thin_v])
    textures = _even_exposure(verts, rec, c2r, rec.images)
    uv = np.zeros((len(faces), 3, 2))
    for i in range(M):
        m = label == i
        if not m.any():
            continue
        h, wpx = rec.depth[i].shape
        u, v, *_ = _project(verts[faces[m]].reshape(-1, 3), c2r[i], rec.K[i], rec.depth[i])
        uv[m] = np.stack([u / wpx, v / h], 1).reshape(-1, 3, 2)

    # Triangles must face the room so a wall can be hidden when viewed from outside.
    cams = c2r[:, :3, 3]
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    toward = np.where((label >= 0)[:, None], cams[label], cams.mean(0)) - tri.mean(1)
    flip = (n * toward).sum(1) < 0
    faces[flip] = faces[flip][:, ::-1]
    uv[flip] = uv[flip][:, ::-1]
    return RoomMesh(verts, faces, label, uv, textures,
                    _wall_colours(verts, faces, label, uv, textures, half, height))


def _wall_colours(verts, faces, label, uv, textures, half, height):
    centre = verts[faces].mean(1)
    out = {}
    for side, axis, at in (("left", 0, -half[0]), ("right", 0, half[0]), ("far", 2, -half[1]),
                           ("door", 2, half[1]), ("floor", 1, 0.0), ("ceiling", 1, height)):
        idx = np.where((np.abs(centre[:, axis] - at) < 0.02) & (label >= 0))[0]
        if len(idx) < 50:
            continue
        idx = idx[:: max(1, len(idx) // 1500)]
        px = []
        for f in idx:
            t = textures[label[f]]
            x, y = uv[f].mean(0)
            px.append(t[min(int(y * t.shape[0]), t.shape[0] - 1),
                        min(int(x * t.shape[1]), t.shape[1] - 1)])
        out[side] = [int(c) for c in np.median(px, 0)]
    return out
