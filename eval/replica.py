"""Accuracy check against Replica rooms, which are precise scans of real rooms.

Not needed to run the app. The dataset has its own research-only terms and is not included.

    python eval/replica.py <replica folder> <results folder> [room ...]

For every room it prints the true size, what we measured, and two errors:
  raw    the depth network's own scale, before the agent corrects anything
  shape  what is left if the scale were perfect: how well walls and proportions are found
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).parent.parent))
from roomview import pipeline
from roomview.config import M_TO_FT
from roomview.layout import SIDES, VOXEL, _peaks, _pick, _refine_axes

FPS = 10          # the test videos hold every 10th scan image, played at 10 fps


def make_video(room: Path) -> Path:
    out = room / "video.mp4"
    if not out.exists():
        files = sorted(room.glob("*.jpg"))
        h, w = cv2.imread(str(files[0])).shape[:2]
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
        for f in files:
            vw.write(cv2.imread(str(f)))
        vw.release()
    return out


def align(ours: np.ndarray, true: np.ndarray):
    """Rotation and scale taking our camera path onto the true one (Umeyama)."""
    a, b = ours - ours.mean(0), true - true.mean(0)
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    s = (S * np.diag(D)).sum() / (a ** 2).sum()
    R = U @ D @ Vt
    miss = np.linalg.norm(s * a @ R.T - b, axis=1)
    return R, s, float(np.sqrt((miss ** 2).mean()))


def true_room(folder: Path, R0: np.ndarray, cams: np.ndarray):
    """The same wall definition as the app, applied to the exact scan."""
    mesh = trimesh.load(folder / "mesh.ply", process=False)
    rng = np.random.default_rng(0)
    area = mesh.area_faces
    pick = rng.choice(len(area), int(area.sum() / VOXEL ** 2), p=area / area.sum())
    P, N = mesh.triangles_center[pick], mesh.face_normals[pick]
    if np.median(((cams.mean(0) - P) * N).sum(1)) < 0:       # make surfaces face the room
        N = -N
    R = _refine_axes(P, N, cams, R0)
    P, N, c = P @ R.T, N @ R.T, cams @ R.T
    out, cands = {}, {}
    for side, (axis, sign) in SIDES.items():
        cs = _peaks(P, N, c, axis, sign)
        k = _pick(cs, side)
        out[side] = cs[k].offset
        cands[side] = [(round(x.offset - out[side], 2), round(x.area, 1)) for x in cs]
    size = [out["right"] - out["left"], out["ceiling"] - out["floor"], out["door"] - out["far"]]
    return np.array(size), cands


def check(room: str, data: Path, results: Path) -> dict:
    r = pipeline.load(results / room)
    traj = np.loadtxt(data / room / "traj.txt").reshape(-1, 4, 4)
    at = [min(round(t * FPS) * 10, len(traj) - 1) for t in r.times]
    R, s, miss = align(r.rec.c2w[:, :3, 3], traj[at, :3, 3])
    truth, cands = true_room(data / room, r.lay.R @ R.T, traj[at, :3, 3])
    got = r.lay.size * r.stretch() / r.scale()[0]            # with the app's own height correction
    best = np.exp(np.log(truth / got).mean())
    return {"room": room, "true_ft": (truth * M_TO_FT).round(1).tolist(),
            "got_ft": (got * M_TO_FT).round(1).tolist(),
            "raw_pct": ((got / truth - 1) * 100).round(1).tolist(),
            "shape_pct": ((got * best / truth - 1) * 100).round(1).tolist(),
            "scale_from_cameras": round(s, 3), "scale_from_walls": round(float(best), 3),
            "camera_path_error_cm": round(miss * 100, 1), "unseen": r.lay.notes,
            "true_candidates": cands}


if __name__ == "__main__":
    data, results = Path(sys.argv[1]), Path(sys.argv[2])
    for name in sys.argv[3:] or sorted(p.name for p in results.iterdir() if p.is_dir()):
        print(json.dumps(check(name, data, results)), flush=True)
