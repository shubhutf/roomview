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
5. Where triangles from two frames meet, shade both towards each other, so the border between
   a brighter and a darker photo does not show as a jagged edge.
"""
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from .layout import SIDES, Layout, surface
from .reconstruct import Reconstruction
from .settle import move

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
    shade: np.ndarray | None = None   # per face corner: F,3,3 brightness correction, 1 = none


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


def _whole_fan(image, K, c2r, v, u, y, reach=0.78):
    """The pixels of a whole fan when only its motor stands out in the depth map.

    Thin blades often melt into the ceiling there, but not in the photo. So their colour is
    cut out around the motor, no further than blades reach. Returns None unless what comes out
    is as thin as a fan."""
    h, w = image.shape[:2]
    vv, uu = np.mgrid[0:h, 0:w]
    ray = np.stack([(uu + 0.5 - K[0, 2]) / K[0, 0], (vv + 0.5 - K[1, 2]) / K[1, 1],
                    np.ones((h, w))], -1) @ c2r[:3, :3].T
    up = ray[..., 1] > 0.15 * np.linalg.norm(ray, axis=-1)
    at = ray[..., [0, 2]] * ((y - c2r[1, 3]) / np.where(up, ray[..., 1], 1))[..., None]
    round_it = up & (np.linalg.norm(at - np.median(at[v, u], 0), axis=-1) < reach)
    mask = np.where(round_it, cv2.GC_PR_BGD, cv2.GC_BGD).astype(np.uint8)
    mask[v, u] = cv2.GC_FGD
    if len(v) < 50 or (mask == cv2.GC_PR_BGD).sum() < 4 * len(v):
        return None
    cv2.setRNGSeed(0)
    cv2.grabCut(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), mask, None, np.zeros((1, 65)),
                np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    fan = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    _, comp = cv2.connectedComponents(fan)
    fan = np.isin(comp, np.setdiff1d(comp[v, u], 0))
    if fan.sum() > 0.35 * round_it.sum():
        return None
    return np.nonzero(fan | (round_it & _third_blade(at, fan, np.median(at[v, u], 0), reach)))


def _add_blades(p, image, shape, K, c2r):
    """Turns the motor of a fan into the whole fan, if the photo shows one."""
    if p["wide"] < 0.15:
        return
    small = cv2.resize(image, shape[::-1], interpolation=cv2.INTER_AREA)
    y = float(np.median(p["y"]))
    more = _whole_fan(small, K, c2r, p["v"], p["u"], y)
    if more is None:
        return
    v, u = more
    ray = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1],
                    np.ones(len(u))], 1) @ c2r[:3, :3].T
    P = c2r[:3, 3] + ray * ((y - c2r[1, 3]) / ray[:, 1])[:, None]
    lo, hi = np.percentile(P, [3, 97], axis=0)
    wide = max(hi[0] - lo[0], hi[2] - lo[2])
    if wide > 0.6:
        p.update(v=v, u=u, P=P, ray=ray, mid=np.median(P, axis=0), wide=wide, whole=True)


def _third_blade(at, fan, middle, reach, cell=0.01):
    """Fans have three blades. Where one shines just like the ceiling behind it, the other two
    still tell where it must be: a spot belongs to it if both others are there one turn on."""
    n = 2 * int(np.ceil(1.3 * reach / cell)) + 1
    seen = np.zeros((n, n), np.uint8)

    def look_up(P):
        k = np.round((P - middle) / cell).astype(int) + n // 2
        ok = ((k >= 0) & (k < n)).all(-1)
        return np.where(ok[..., None], k, 0), ok

    k, ok = look_up(at[fan])
    seen[k[ok, 0], k[ok, 1]] = 1
    seen = cv2.morphologyEx(seen, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    turns = [np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
             for a in np.radians([120, 240])]

    def after_turn(P, turn, c):
        k, ok = look_up((P - c) @ turn.T + c)
        return ok & (seen[k[..., 0], k[..., 1]] > 0)

    some = at[fan][::max(1, fan.sum() // 2000)]
    centres = [middle + cell * np.array([a, b]) for a in range(-8, 9, 2) for b in range(-8, 9, 2)]
    centre = max(centres, key=lambda c: after_turn(some, turns[0], c).sum())
    return after_turn(at, turns[0], centre) & after_turn(at, turns[1], centre)


def _fans(depth, K, c2r, height, images=None):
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
                part = dict(i=i, v=v, u=u, P=P, ray=ray, eye=c2r[i][:3, 3], y=P[:, 1],
                            mid=np.median(P, axis=0), wide=wide,
                            whole=wide > 0.7 and wide > 1.5 * (hi[1] - lo[1]))
                parts.append(part)
    if images is not None and not any(p["whole"] for p in parts):
        for p in parts:                                              # at most motors so far
            _add_blades(p, images[p["i"]], depth[p["i"]].shape, K[p["i"]], c2r[p["i"]])
    fans = []
    for p in sorted(parts, key=lambda p: -p["wide"]):
        near = [f for f in fans if np.hypot(*(f[0]["mid"] - p["mid"])[[0, 2]]) < 0.8]
        if near:
            near[0].append(p)                                       # maybe just a blade tip
        elif p["whole"]:
            fans.append([p])
    for fan in fans:
        y = np.median(np.concatenate([p["y"] for p in fan if p["whole"]]))
        for p in fan:
            p["P"] = p["eye"] + p["ray"] * ((y - p["eye"][1]) / p["ray"][:, 1])[:, None]
        _one_fan(fan)
    return [p for fan in fans for p in fan]


def _one_fan(fan, near=0.025, least=0.6):
    """Slides what each photo shows of a fan onto the photo that shows most of it.

    The cameras are a few centimetres off, up high even more, and a fan drawn twice 15 cm apart
    looks like a fan with six blades. `at` is where the points belong; None if they do not fit."""
    best = max(fan, key=lambda p: (p["whole"], len(p["P"])))
    best["at"] = best["P"]
    to = best["P"][:, [0, 2]]
    tree = cKDTree(to)
    for p in fan:
        if p is best:
            continue
        P = p["P"][:, [0, 2]]
        some = P[::max(1, len(P) // 1500)]
        found = 0, None
        for dx in np.arange(-0.4, 0.41, 0.1):
            for dz in np.arange(-0.4, 0.41, 0.1):
                turn, shift = np.eye(2), np.array([dx, dz])
                for reach in (0.15, 0.1, 0.06, 0.04, 0.03, 0.03):
                    gap, k = tree.query(some @ turn.T + shift, distance_upper_bound=reach)
                    ok = np.isfinite(gap)
                    if ok.sum() < 30:
                        break
                    a, b = some[ok], to[k[ok]]
                    U, _, Vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
                    turn = Vt.T @ np.diag([1, np.linalg.det(Vt.T @ U.T)]) @ U.T
                    shift = b.mean(0) - turn @ a.mean(0)
                far = np.abs(some @ turn.T + shift - some).max()
                if turn[0, 0] < 0.97 or far > 0.35:      # that would be another blade
                    continue
                fits = np.isfinite(tree.query(some @ turn.T + shift, distance_upper_bound=near)[0])
                if fits.mean() > found[0]:
                    found = fits.mean(), (turn, shift)
        p["at"] = None
        if found[0] > least:
            turn, shift = found[1]
            Q = P @ turn.T + shift
            p["at"] = np.column_stack([Q[:, 0], p["P"][:, 1], Q[:, 1]])


def _behind_fans(fans, c2r, K, shape, aim, height, reach=0.15):
    """Per frame, the pixels where a fan hangs in front. Not every frame shows a fan clearly
    enough to notice it there, but once one does, its place is known for all."""
    h, w = shape
    out = np.zeros((len(c2r), h, w), bool)
    if not fans:
        return out
    P = np.concatenate([p["P"] for p in fans])
    for i in range(len(c2r)):
        Q = aim(np.column_stack([P[:, 0], np.full(len(P), height), P[:, 2]]), i)
        Q[:, 1] = P[:, 1]                                # it slides along with the ceiling
        cam = (Q - c2r[i][:3, 3]) @ c2r[i][:3, :3]
        cam = cam[cam[:, 2] > 0.2]
        u = cam[:, 0] / cam[:, 2] * K[i][0, 0] + K[i][0, 2]
        v = cam[:, 1] / cam[:, 2] * K[i][1, 1] + K[i][1, 2]
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if ok.any():
            m = np.zeros((h, w), np.uint8)
            m[v[ok].astype(int), u[ok].astype(int)] = 1
            r = int(np.ceil(reach * K[i][0, 0] / np.median(cam[ok, 2])))    # cameras are not exact
            out[i] = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                             (2 * r + 1, 2 * r + 1))) > 0
    return out


def _sheets(parts, shape, min_px=100):
    """Triangles straight from the pixels of the frame that saw most of a fan; other frames
    only add what that one missed. Also returns where each corner was in its own photo."""
    V, F, L, n = [np.zeros((0, 3))], [np.zeros((0, 3), int)], [np.zeros(0, int)], 0
    seen = [np.zeros((0, 3))]
    if len(parts) > 1:
        parts = [p for p in parts if p["at"] is not None] or [max(parts, key=lambda p: len(p["P"]))]
    left = [np.ones(len(p["P"]), bool) for p in parts]
    while parts:
        k = int(np.argmax([m.sum() for m in left]))
        if left[k].sum() < min_px:
            break
        p, m = parts[k], left[k].copy()
        P = p["P"][m] if p["at"] is None else p["at"][m]
        idx = np.full(shape, -1)
        idx[p["v"][m], p["u"][m]] = np.arange(len(P))
        a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
        f = np.concatenate([np.stack(t, -1).reshape(-1, 3) for t in ((a, b, c), (a, c, d))])
        f = f[(f >= 0).all(1)]
        V.append(P)
        seen.append(p["P"][m])
        F.append(f + n)
        L.append(np.full(len(f), p["i"]))
        n += len(P)
        tree = cKDTree(P)
        for j, q in enumerate(parts):
            if left[j].any():
                left[j][left[j]] = tree.query(q["at"][left[j]])[0] > 0.03
        left[k][:] = False
    return np.concatenate(V), np.concatenate(F), np.concatenate(L), np.concatenate(seen)


def _square(depth, K, c2r, boxes, room, front=0.25, spill=0.1):
    """Cupboards are boxes, but glossy doors reflect the room and get a wild depth. Put every
    pixel that looks at the box exactly on it, unless something clearly stands in front.
    Pixels just past its edge look at the wall or floor behind it (`room`: its two corners)."""
    h, w = depth.shape
    v, u = np.mgrid[:h, :w]
    ray = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1],
                    np.ones((h, w))], -1) @ c2r[:3, :3].T
    ray = np.where(np.abs(ray) < 1e-9, 1e-9, ray)
    eye, out = c2r[:3, 3], depth.copy()
    shell = np.maximum((room[0] - eye) / ray, (room[1] - eye) / ray).min(-1)
    for lo, hi in boxes:
        lo, hi = np.asarray(lo), np.asarray(hi)
        if ((eye > lo) & (eye < hi)).all():
            continue
        a, b = (lo - eye) / ray, (hi - eye) / ray
        near, far = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
        hit = (near < far) & (near > 0.05)
        P = eye + ray * depth[..., None]
        close = ((P > lo - spill) & (P < hi + spill)).all(-1) & (depth > 0)
        out[hit & (depth > near - front)] = near[hit & (depth > near - front)]
        past = close & ~hit                               # blurred over the edge of the box
        out[past] = np.maximum(shell[past], 0)
    return out


def _flatten(rec, lay, narrow, boxes=(), c2r=None, reach=0.16):
    """Depth with walls made flat (for painting), and the same without object outlines
    (for building the surface; 0 = ignore)."""
    painted, solid = rec.depth.copy(), rec.depth.copy()
    for i, d in enumerate(rec.depth):
        P, N, _ = surface(rec, i)
        P, N = P @ lay.R.T, N @ lay.R.T
        eye = lay.R @ rec.c2w[i, :3, 3]
        gap = np.full(d.shape, reach)
        for side, (axis, sign) in SIDES.items():
            sheets = np.array(lay.sheets(side))
            at = sheets[np.abs(P[..., axis, None] - sheets).argmin(-1)]
            off = np.abs(P[..., axis] - at)
            run = P[..., axis] - eye[axis]
            m = (off < gap) & (N[..., axis] * sign > 0.85) & (np.abs(run) > 0.1) & ~narrow[i]
            painted[i][m] = d[m] * ((at[m] - eye[axis]) / run[m])
            gap[m] = off[m]
        if boxes:
            w, h, l = lay.size
            room = np.array([[-w / 2, 0, -l / 2], [w / 2, h, l / 2]])
            painted[i] = _square(painted[i], rec.K[i], c2r[i], boxes, room)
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


def _label_faces(verts, faces, rec, c2r, sharp, aim, see_through=False, slack=0.06, prefer=(),
                 veil=None, half=None):
    """Best frame per triangle, preferring the same frame as its neighbours (fewer seams).
    A photo taken from outside, through the doorway, must not paint the wall it looks past.
    Where `veil` says something hangs in front, a frame is only used if no other one can be.
    Also returns which triangles that happened to."""
    tri = verts[faces]
    centre = tri.mean(1)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    F, M = len(faces), len(c2r)
    score, veiled = np.zeros((F, M), np.float32), np.zeros((F, M), bool)
    for i in range(M):
        h, w = rec.depth[i].shape
        u, v, z, d, ok = _project(aim(centre, i), c2r[i], rec.K[i], rec.depth[i])
        if veil is not None:
            veiled[:, i] = ok & veil[i][np.clip(v, 0, h - 1).astype(int),
                                        np.clip(u, 0, w - 1).astype(int)]
        for k in range(3):                               # all corners must be in the picture
            uu, vv, _, _, inside = _project(aim(tri[:, k], i), c2r[i], rec.K[i], rec.depth[i])
            ok &= inside
        close = np.maximum(slack, slack * 0.67 * z)              # not hidden behind something
        ok &= (d > z - close) if see_through else (np.abs(d - z) < close)
        for axis, end in zip((0, 2), half or ()):
            if abs(c2r[i][axis, 3]) > end:
                ok &= np.abs(centre[:, axis] - np.copysign(end, c2r[i][axis, 3])) > 0.03
        ray = c2r[i][:3, 3] - centre
        facing = np.abs((n * ray).sum(1)) / (np.linalg.norm(ray, axis=1) + 1e-9)
        edge = np.minimum.reduce([u / w, v / h, 1 - u / w, 1 - v / h]).clip(0, 0.12) / 0.12
        s = facing / np.maximum(z, 0.6) * (0.3 + 0.7 * edge) * sharp[i]
        for frame, x1, y1, x2, y2 in prefer:
            if frame == i:
                s = s * np.where((u > x1 * w) & (u < x2 * w) & (v > y1 * h) & (v < y2 * h), 20, 1)
        score[:, i] = np.where(ok & (facing > 0.12), s, 0)
    clear = np.where(veiled, 0, score)
    hidden = score.any(1) & ~clear.any(1)
    score = np.where(hidden[:, None], score, clear)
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
    return label, hidden


def _even_exposure(verts, rec, c2r, textures, aim=lambda P, i: P):
    """Phones change exposure while panning; find one gain per frame that evens it out."""
    rng = np.random.default_rng(0)
    P = verts[rng.choice(len(verts), min(6000, len(verts)), replace=False)]
    M = len(c2r)
    col = np.full((len(P), M, 3), np.nan)
    for i in range(M):
        h, w = rec.depth[i].shape
        u, v, z, d, ok = _project(aim(P, i), c2r[i], rec.K[i], rec.depth[i])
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


def _level_seams(verts, faces, label, uv, textures, hold=0.08, pull=0.002):
    """One smooth brightness correction per frame patch, so that patches agree where they meet.

    Unknown: a correction (log, per colour) for every vertex in every patch it belongs to.
    Wanted: no difference across a seam, slow change inside a patch, little change overall.
    """
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import cg
    shade = np.ones((len(faces), 3, 3))
    # Surfaces that lie on top of each other have separate vertices; join them by position.
    _, spot = np.unique(np.round(verts / 0.02).astype(np.int64), axis=0, return_inverse=True)
    spot, on = spot.ravel(), label >= 0
    M = len(textures)
    key = spot[faces[on]] * M + label[on][:, None]
    nodes, idx = np.unique(key, return_inverse=True)
    idx, n = idx.reshape(-1, 3), len(nodes)
    colour, count = np.zeros((n, 3)), np.zeros(n)
    where = label[on]
    for i in np.unique(where):
        blur = cv2.GaussianBlur(textures[i], (0, 0), 6)
        H, W = blur.shape[:2]
        m = where == i
        q = uv[on][m].reshape(-1, 2)
        c = blur[np.clip(q[:, 1] * H, 0, H - 1).astype(int), np.clip(q[:, 0] * W, 0, W - 1).astype(int)]
        np.add.at(colour, idx[m].ravel(), np.log(np.maximum(c.astype(float), 8)))
        np.add.at(count, idx[m].ravel(), 1)
    colour /= count[:, None]
    same = nodes[1:] // M == nodes[:-1] // M              # one spot, two frames
    a, b = np.where(same)[0], np.where(same)[0] + 1
    diff = colour[b] - colour[a]
    fits = np.abs(diff).max(1) < 0.7                      # else they show different things
    a, b, diff = a[fits], b[fits], diff[fits]
    e = np.unique(np.sort(np.concatenate([idx[:, [0, 1]], idx[:, [1, 2]], idx[:, [2, 0]]]), 1), axis=0)
    p, q = np.concatenate([a, e[:, 0]]), np.concatenate([b, e[:, 1]])
    w = np.concatenate([np.ones(len(a)), np.full(len(e), hold)])
    A = coo_matrix((np.concatenate([-w, -w]), (np.concatenate([p, q]), np.concatenate([q, p]))), (n, n))
    A = (A + diags(-np.asarray(A.sum(1)).ravel() + pull)).tocsr()
    fix = np.zeros((n, 3))
    for ch in range(3):
        rhs = np.bincount(a, diff[:, ch], n) - np.bincount(b, diff[:, ch], n)
        fix[:, ch] = cg(A, rhs, maxiter=600, M=diags(1 / A.diagonal()))[0]
    # Brightness may change a lot, colour only a little.
    level = fix.mean(1, keepdims=True)
    fix = np.clip(level, -0.6, 0.6) + np.clip(fix - level, -0.12, 0.12)
    shade[on] = np.exp(fix)[idx]
    return shade


def build_mesh(rec: Reconstruction, lay: Layout, sharpness=None,
               progress=lambda msg, frac: None, repairs=None, settled=None) -> RoomMesh:
    c2r = room_cameras(rec, lay)
    w, height, d = lay.size
    half = (w / 2, d / 2)
    progress("Building the 3D surface", 0.1)
    fans = _fans(rec.depth, rec.K, c2r, height, rec.images)
    narrow = np.zeros(rec.depth.shape, bool)
    for p in fans:
        narrow[p["i"], p["v"], p["u"]] = True
    aim = (lambda P, i: move(P, settled[i], lay.size)) if settled else (lambda P, i: P)
    veil = _behind_fans(fans, c2r, rec.K, rec.depth.shape[1:], aim, height)
    boxes = list(repairs.boxes.values()) if repairs else []
    flat, solid = _flatten(rec, lay, narrow, boxes, c2r)
    if repairs:
        for i in repairs.drop:
            flat[i][:] = solid[i][:] = 0
        fans = [p for p in fans if p["i"] not in repairs.drop
                and (repairs.fan is None or p["i"] == repairs.fan)]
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
    prefer = repairs.paint if repairs else ()
    label, hidden = _label_faces(verts, faces, rec, c2r, sharp, aim, prefer=prefer, veil=veil,
                                 half=half)
    bare = label < 0                                     # be less strict where nothing fitted
    if bare.any():
        label[bare], hidden[bare] = _label_faces(verts, faces[bare], rec, c2r, sharp, aim,
                                                 slack=0.15, veil=veil, half=half)
    back_v, back_f = _backing(half, height)
    back_l, back_h = _label_faces(back_v, back_f, rec, c2r, sharp, aim, see_through=True, veil=veil,
                                  half=half)
    keep = back_l >= 0                                   # the rest was never filmed
    thin_v, thin_f, thin_l, thin_seen = _sheets(fans, rec.depth.shape[1:])
    faces = np.concatenate([faces, back_f[keep] + len(verts), thin_f + len(verts) + len(back_v)])
    label = np.concatenate([label, back_l[keep], thin_l])
    hidden = np.concatenate([hidden, back_h[keep], np.zeros(len(thin_l), bool)])
    photo = np.concatenate([verts, back_v, thin_seen])   # where the photos show each corner
    verts = np.concatenate([verts, back_v, thin_v])
    textures = _even_exposure(verts, rec, c2r, rec.images, aim)
    uv = np.zeros((len(faces), 3, 2))
    for i in range(M):
        m = label == i
        if not m.any():
            continue
        h, wpx = rec.depth[i].shape
        u, v, *_ = _project(aim(photo[faces[m]].reshape(-1, 3), i), c2r[i], rec.K[i], rec.depth[i])
        uv[m] = np.stack([u / wpx, v / h], 1).reshape(-1, 3, 2)

    # A bit of ceiling the fan hides in every photo gets the colour of the ceiling next to it.
    if hidden.any():
        mid = verts[faces].mean(1)
        up = np.abs(mid[:, 1] - height) < 0.3
        up[len(faces) - len(thin_f):] = False            # not the fan itself
        beside = np.where(up & ~hidden & (label >= 0))[0]
        hidden = np.where(up & hidden)[0]
        if len(beside) and len(hidden):
            near = cKDTree(mid[beside]).query(mid[hidden], 60)[1].clip(0, len(beside) - 1)
            plain = np.median(_brightness(textures, label, uv, beside)[near], 1)
            fan = _brightness(textures, label, uv, hidden) < 0.7 * plain    # else it is ceiling
            k = beside[near[fan, 0]]
            label[hidden[fan]], uv[hidden[fan]] = label[k], uv[k].mean(1, keepdims=True)

    shade = _level_seams(verts, faces, label, uv, textures)

    # Triangles must face the room so a wall can be hidden when viewed from outside.
    cams = c2r[:, :3, 3]
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    toward = np.where((label >= 0)[:, None], cams[label], cams.mean(0)) - tri.mean(1)
    flip = (n * toward).sum(1) < 0
    faces[flip] = faces[flip][:, ::-1]
    uv[flip] = uv[flip][:, ::-1]
    shade[flip] = shade[flip][:, ::-1]
    return RoomMesh(verts, faces, label, uv, textures,
                    _wall_colours(verts, faces, label, uv, textures, half, height), shade)


def _brightness(textures, label, uv, faces):
    out = np.zeros(len(faces))
    mid = uv[faces].mean(1).clip(0, 0.999)
    for i in np.unique(label[faces]):
        m, t = label[faces] == i, textures[i]
        out[m] = t[(mid[m, 1] * t.shape[0]).astype(int), (mid[m, 0] * t.shape[1]).astype(int)].mean(-1)
    return out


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
