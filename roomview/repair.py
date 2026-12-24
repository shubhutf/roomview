"""Look at the finished room, repair what is broken, and keep a repair only if it helps.

Every video frame has a known place in the room, so the model can be drawn from exactly there
and put next to the real photo. Claude compares the two and names what is wrong. It cannot
repaint anything itself: it chooses from a few repairs (take the fan from one photo, square up
a cupboard, leave a badly placed frame out) and the room is built again. Then all photos are
compared once more, by plain arithmetic. If the match got worse, the repair is undone.
"""
import copy
from dataclasses import dataclass, field

import cv2
import numpy as np

from .settle import move

SIZE = 256                 # long side of the drawn views used for scoring


@dataclass
class Repairs:
    fan: int | None = None                              # take ceiling fans from this frame only
    drop: list[int] = field(default_factory=list)       # leave these frames out
    boxes: dict = field(default_factory=dict)           # label -> lo, hi corners to square up
    paint: list = field(default_factory=list)           # frame, x1, y1, x2, y2 (picture shares)


def draw(mesh, c2r, K, depth_shape, long_side=SIZE, verts=None):
    """The mesh seen from one camera: colours, and which pixels show anything at all."""
    h, w = depth_shape
    s = long_side / max(h, w)
    H, W = round(h * s), round(w * s)
    C = ((mesh.verts if verts is None else verts) - c2r[:3, 3]) @ c2r[:3, :3]
    tri = C[mesh.faces]
    ok = (mesh.label >= 0) & (tri[..., 2] > 0.05).all(1)
    # The viewer hides the backs of surfaces, so do the same here.
    ok &= (np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * tri.mean(1)).sum(1) < 0
    px = np.stack([(tri[..., 0] / np.maximum(tri[..., 2], 0.05) * K[0, 0] + K[0, 2]) * s,
                   (tri[..., 1] / np.maximum(tri[..., 2], 0.05) * K[1, 1] + K[1, 2]) * s], -1)
    ok &= (px.max(1) > 0).all(1) & (px.min(1) < [W, H]).all(1)
    a, b = px[:, 1] - px[:, 0], px[:, 2] - px[:, 0]
    area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    idx = np.where(ok)[0]
    many = np.clip(np.ceil(area[idx] * 4), 3, 40_000).astype(int)
    f = np.repeat(idx, many)
    k = np.arange(len(f)) - np.repeat(np.cumsum(many) - many, many)
    r1, r2 = (0.5 + k * 0.7548776662) % 1, (0.5 + k * 0.5698402909) % 1     # even scatter
    over = r1 + r2 > 1
    r1, r2 = np.where(over, 1 - r1, r1), np.where(over, 1 - r2, r2)
    bary = np.stack([1 - r1 - r2, r1, r2], 1)
    P = (tri[f] * bary[..., None]).sum(1)
    x = ((P[:, 0] / P[:, 2] * K[0, 0] + K[0, 2]) * s).astype(int)
    y = ((P[:, 1] / P[:, 2] * K[1, 1] + K[1, 2]) * s).astype(int)
    inside = (x >= 0) & (y >= 0) & (x < W) & (y < H)
    f, bary, z, at = f[inside], bary[inside], P[inside, 2], (y * W + x)[inside]
    order = np.lexsort((z, at))
    at, first = np.unique(at[order], return_index=True)
    f, bary = f[order][first], bary[order][first]
    uv = (mesh.uv[f] * bary[..., None]).sum(1)
    shade = 1 if mesh.shade is None else (mesh.shade[f] * bary[..., None]).sum(1)
    col = np.zeros((len(f), 3))
    for i in np.unique(mesh.label[f]):
        m = mesh.label[f] == i
        t = mesh.textures[i]
        col[m] = t[np.clip(uv[m, 1] * t.shape[0], 0, t.shape[0] - 1).astype(int),
                   np.clip(uv[m, 0] * t.shape[1], 0, t.shape[1] - 1).astype(int)]
    out, seen = np.zeros((H * W, 3), np.uint8), np.zeros(H * W, bool)
    out[at], seen[at] = np.clip(col * shade, 0, 255), True
    return out.reshape(H, W, 3), seen.reshape(H, W)


def seen_through(rec, c2r, lo, hi) -> float:
    """Share of the lines of sight through a box that end clearly behind it. A photo pasted on a
    box that is not there still looks right from where it was taken; the depth gives it away."""
    lo, hi, total, behind = np.asarray(lo), np.asarray(hi), 0, 0
    for d, K, T in zip(rec.depth, rec.K, c2r):
        h, w = d.shape
        v, u = np.mgrid[2:h:4, 2:w:4]
        ray = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1],
                        np.ones(u.shape)], -1) @ T[:3, :3].T
        ray = np.where(np.abs(ray) < 1e-9, 1e-9, ray)
        a, b = (lo - T[:3, 3]) / ray, (hi - T[:3, 3]) / ray
        near, far = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
        hit = (near > 0.05) & (far - near > 0.1)         # not just grazing an edge
        total += hit.sum()
        behind += (hit & (d[v, u] > far * 1.08 + 0.1)).sum()
    return behind / max(total, 1)


def mismatch(photo, drawn, seen) -> np.ndarray:
    """0 to 1 per pixel: how different the drawn view is, ignoring overall brightness."""
    a = cv2.resize(photo, drawn.shape[1::-1], interpolation=cv2.INTER_AREA).astype(np.float32)
    a, b = cv2.GaussianBlur(a, (0, 0), 2), cv2.GaussianBlur(drawn.astype(np.float32), (0, 0), 2)
    if seen.any():
        b *= np.clip(np.median(a[seen]) / max(np.median(b[seen]), 1), 0.5, 2)
    return np.where(seen, np.clip(np.abs(a - b).mean(-1) / 90, 0, 1), 1)


def compare(rec, c2r, mesh, settled=None, size=None):
    """Average mismatch per frame, and the drawn views."""
    scores, views = [], []
    for i, photo in enumerate(rec.images):
        verts = move(mesh.verts, settled[i], size) if settled else None
        view, seen = draw(mesh, c2r[i], rec.K[i], rec.depth[i].shape, verts=verts)
        scores.append(float(mismatch(photo, view, seen).mean()))
        views.append(view)
    return np.array(scores), views


def side_by_side(photo, view, number: int) -> np.ndarray:
    h = 640
    pair = [cv2.resize(im, (round(im.shape[1] * h / im.shape[0]), h), interpolation=cv2.INTER_AREA)
            for im in (photo, view)]
    out = np.concatenate([pair[0], np.full((h, 6, 3), 255, np.uint8), pair[1]], 1)
    for text, x in ((f"{number} photo", 8), ("3D model", pair[0].shape[1] + 14)):
        cv2.putText(out, text, (x, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(out, text, (x, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return out


def worst_and_spread(scores, n=8) -> list[int]:
    """Half the views where the match is worst, half spread over the whole video."""
    worst = list(np.argsort(-scores)[:n // 2])
    rest = [i for i in np.linspace(0, len(scores) - 1, n).round().astype(int) if i not in worst]
    return sorted(int(i) for i in worst + rest[:n - len(worst)])


def repair_loop(room, build, look, say=lambda msg: None, rounds=4):
    """build(repairs) -> mesh. look(pictures, notes, room) lets Claude (or a test) change
    room.repairs. Returns the best mesh and a record of what was tried."""
    from .mesh import room_cameras
    room.repairs = getattr(room, "repairs", None) or Repairs()
    c2r = room_cameras(room.rec, room.lay)
    mesh = build(room.repairs)                           # also fits the photos to the walls
    fit = getattr(room, "settled", None), room.lay.size
    scores, views = compare(room.rec, c2r, mesh, *fit)
    history = [{"round": 0, "mismatch": round(float(scores.mean()), 4), "kept": True}]
    notes = []
    for k in range(1, rounds + 1):
        say(f"Claude is checking the finished room, round {k}")
        before = copy.deepcopy(room.repairs)
        show = worst_and_spread(scores)
        try:
            look([side_by_side(room.rec.images[i], views[i], i) for i in show], notes, room)
            if room.repairs == before:
                break                                    # nothing left that it can improve
            say("Rebuilding with the repairs")
            new = build(room.repairs)
            s, v = compare(room.rec, c2r, new, *fit)
        except Exception as e:                           # keep the last room that was checked
            room.repairs = before
            history.append({"round": k, "kept": False, "problem": f"{type(e).__name__}: {e}"})
            break
        better = s.mean() < 0.997 * scores.mean()        # a tie is not worth a change
        history.append({"round": k, "mismatch": round(float(s.mean()), 4), "kept": bool(better),
                        "repairs": _words(before, room.repairs)})
        notes.append(f"Round {k}: {history[-1]['repairs']}. Mismatch {scores.mean():.4f} -> "
                     f"{s.mean():.4f}, " + ("kept." if better else "worse, so undone."))
        if better:
            mesh, scores, views = new, s, v
        else:
            room.repairs = before
    for item in room.found.items:                        # a squared-up cupboard has a new size
        if item.label in room.repairs.boxes:
            lo, hi = np.array(room.repairs.boxes[item.label])
            item.centre, item.size = ((lo + hi) / 2).tolist(), (hi - lo).tolist()
    return mesh, history


def _words(a: Repairs, b: Repairs) -> str:
    out = []
    if a.fan != b.fan:
        out.append(f"fan from frame {b.fan}")
    out += [f"left out frame {i}" for i in b.drop if i not in a.drop]
    out += [f"squared up {k}" for k, v in b.boxes.items() if a.boxes.get(k) != v]
    out += [f"painted an area from frame {p[0]}" for p in b.paint if p not in a.paint]
    return ", ".join(out)
