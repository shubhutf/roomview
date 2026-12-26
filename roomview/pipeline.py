"""Video in, room out. Each step writes to the job folder so a run can be inspected later."""
import base64
import json
import pickle
import re
import time
from pathlib import Path

import numpy as np

from . import config
from .config import M_TO_FT
from .frames import extract_frames
from .glb import write_glb
from .layout import SIDES, find_layout
from .mesh import RoomMesh, build_mesh, room_cameras
from .repair import repair_loop
from .settle import height_fix, settle
from .tools import RoomTools

WEB = config.ROOT / "web"
LIKELY = 1.64            # the page says "within X%", so X must hold 9 times out of 10, not 2 in 3


def analyse(video, job: Path, say=lambda msg, frac=None: None) -> RoomTools:
    """Frames, cameras, depth and walls: everything before the agent."""
    job.mkdir(parents=True, exist_ok=True)
    say("Picking the sharpest frames", 0.03)
    frames = extract_frames(video, config.MAX_FRAMES)
    from .reconstruct import reconstruct              # imports torch, so only when needed
    rec = reconstruct([f.image for f in frames], lambda m, f: say(m, 0.05 + 0.5 * f),
                      follow=[f.follow for f in frames],
                      between=[f.between for f in frames])
    say("Finding the walls, floor and ceiling", 0.56)
    room = RoomTools(rec, find_layout(rec))
    room.height_fix = (room.lay.chosen["ceiling"], height_fix(rec, room.lay))
    room.sharpness = [f.sharpness for f in frames]
    room.times = [f.time_s for f in frames]
    save(room, job)
    return room


def save(room: RoomTools, job: Path) -> None:
    (job / "session.pkl").write_bytes(pickle.dumps(room))


def load(job: Path) -> RoomTools:
    return pickle.loads((job / "session.pkl").read_bytes())   # our own file, never an upload


def build(room: RoomTools, repairs=None, say=lambda msg, frac=None: None) -> RoomMesh:
    planes = {side: room.lay.offset(side) for side in SIDES}
    if getattr(room, "settled", None) is None or room.settled_on != planes:
        say("Fitting the photos together on the walls", 0.79)
        room.settled, room.settled_on = settle(room.rec, room.lay), planes
    return build_mesh(room.rec, room.lay, getattr(room, "sharpness", None),
                      lambda m, f: say(m, 0.8 + 0.17 * f), repairs, room.settled)


def render(room: RoomTools, job: Path, say=lambda msg, frac=None: None, mesh=None) -> dict:
    """Mesh, textures and the self-contained viewer file."""
    mesh = mesh or build(room, getattr(room, "repairs", None), say)
    mesh.verts = mesh.verts * room.stretch()             # real metres from here on
    data = describe(room, mesh)
    glb = write_glb(mesh, 1.0)
    (job / "room.glb").write_bytes(glb)
    (job / "room.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    (job / "room.html").write_text(viewer_html(data, glb), encoding="utf-8")
    return data


def phone(raw: str | None) -> str:
    """A WhatsApp number as wa.me wants it: country code first, digits only."""
    raw = (raw or "").strip()
    if not raw:
        return ""
    digits = re.sub(r"[^0-9]", "", raw)
    if raw.startswith("00"):
        digits = digits[2:]
    elif not raw.startswith("+"):
        digits = digits.lstrip("0")
        if len(digits) == 10:                         # an Indian mobile without +91
            digits = "91" + digits
    if re.search(r"[^0-9\s()+.-]", raw) or not 9 < len(digits) < 16:
        raise ValueError("Enter the WhatsApp number with its country code, like +91 98765 43210.")
    return digits


def process(video, job: Path, known: dict | None = None, use_agent: bool = True,
            say=lambda msg, frac=None: None, contact: str = "", tile_cm: float | None = None,
            known_object: dict | None = None) -> dict:
    t0 = time.time()
    room = analyse(video, job, say)
    room.contact = contact
    for what, ft in (known or {}).items():
        room.add_host_measurement(what, ft)
    room.known_object = known_object
    if tile_cm:
        say("Counting the floor tiles", 0.59)
        try:
            for side, got in room.count_tiles(tile_cm).items():
                room.found.log.append(f"Tiles, {side}: {got}")
        except Exception as e:                        # a floor it cannot read is not a failure
            room.found.log.append(f"Tiles could not be counted: {type(e).__name__}: {e}")
    usage, problem = None, None
    from . import agent
    if use_agent and agent.available():
        say("Claude is checking the sizes", 0.6)
        steps = iter(np.linspace(0.61, 0.79, 25))
        try:
            usage = agent.run_agent(room, lambda m: say(m, float(next(steps, 0.79))))
        except Exception as e:                        # the room is still useful without it
            problem = f"{type(e).__name__}: {e}"
            say("Claude could not finish, using the 3D model's own scale", 0.79)
    elif use_agent:
        problem = "No ANTHROPIC_API_KEY set"
    mesh, checks = None, []
    if usage and config.REPAIR_ROUNDS:
        mesh, checks = repair_loop(room, lambda r: build(room, r),
                                   agent.inspector(lambda m: say(m, 0.85), usage=usage),
                                   lambda m: say(m, 0.85), config.REPAIR_ROUNDS)
    save(room, job)
    data = render(room, job, say, mesh)
    data["run"] = {"seconds": round(time.time() - t0), "agent": room.found.agent,
                   "agent_problem": problem, "usage": usage, "checks": checks}
    (job / "room.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    say("Done", 1.0)
    return data


def describe(room: RoomTools, mesh: RoomMesh) -> dict:
    s, err = room.stretch(), room.scale()[1]
    w, h, d = room.lay.size * s
    grid = _floor_grid(mesh.verts, w, h, d)
    spots, start = _standing_spots(room, s, w, d, grid)
    refs = [{"object": r.object, "known_ft": r.known_ft, "used": r.used,
             "got_ft": round(r.measured_ft * room.scale()[0], 3),
             "tape": r.source == "host", "set": r.axis is not None} for r in room.found.references]
    return {
        "room_type": room.found.room_type, "summary": room.found.summary,
        "size_m": [round(float(x), 4) for x in (w, h, d)],
        "size_ft": [round(float(x) * M_TO_FT, 2) for x in (w, h, d)],
        "area_sqft": round(float(w * d) * M_TO_FT ** 2),
        "error_pct": int(np.ceil(LIKELY * err * 100)),
        "unseen": [side for side in SIDES if room.lay.chosen[side] is None],
        "notes": room.lay.notes, "references": refs,
        "items": [{"kind": i.kind, "label": i.label, "wall": i.wall,
                   "centre": [round(float(c), 3) for c in i.centre * s],
                   "size": [round(float(c), 3) for c in i.size * s]} for i in room.found.items],
        "visit_checks": room.found.visit_checks,
        "seen_pct": _seen(mesh, room.lay.size * s), "colours": mesh.wall_colour,
        "grid": grid, "spots": spots, "start": start, "log": room.found.log,
        "contact": getattr(room, "contact", ""),
    }


def _floor_grid(V, w, h, d, cell=0.1) -> dict:
    """What already stands on the floor: lowest and highest surface in each 10 cm square."""
    nx, nz = int(np.ceil(w / cell)), int(np.ceil(d / cell))
    m = ((V[:, 1] > 0.1) & (V[:, 1] < min(2.0, h - 0.1))
         & (np.abs(V[:, 0]) < w / 2 - 0.1) & (np.abs(V[:, 2]) < d / 2 - 0.1))
    P = V[m]
    i = np.clip(((P[:, 0] + w / 2) / cell).astype(int), 0, nx - 1)
    k = np.clip(((P[:, 2] + d / 2) / cell).astype(int), 0, nz - 1)
    at = k * nx + i
    lo, hi = np.full(nx * nz, 99.0), np.zeros(nx * nz)
    np.minimum.at(lo, at, P[:, 1])
    np.maximum.at(hi, at, P[:, 1])
    few = np.bincount(at, minlength=nx * nz) < 2           # single stray points
    lo[few], hi[few] = 99, 0
    return {"cell": cell, "nx": nx, "nz": nz,
            "tops": [[round(float(a), 2), round(float(b), 2)] for a, b in zip(lo, hi)]}


def _standing_spots(room, s, w, d, grid):
    """Places the video was filmed from, where the 3D view looks best."""
    c2r = room_cameras(room.rec, room.lay)
    tops = np.array(grid["tops"]).reshape(grid["nz"], grid["nx"], 2)

    def free(x, z):
        i, k = int((x + w / 2) / grid["cell"]), int((z + d / 2) / grid["cell"])
        area = tops[max(k - 2, 0):k + 3, max(i - 2, 0):i + 3]
        return not ((area[..., 0] < 1.7) & (area[..., 1] > 0.15)).any()

    mx, mz = w / 2 - 0.4, d / 2 - 0.4
    path = np.clip(c2r[:, [0, 2], 3] * s[[0, 2]], [-mx, -mz], [mx, mz])
    spots = []
    for x, z in [*path, (0.0, 0.0)]:
        if free(x, z) and all(np.hypot(x - a, z - b) > 0.8 for a, b in spots):
            spots.append([round(float(x), 2), round(float(z), 2)])
    # The camera may have hovered over furniture; add open floor so there is somewhere to walk.
    floor = [(x, z) for x in np.arange(-mx, mx + 0.01, 0.2) for z in np.arange(-mz, mz + 0.01, 0.2)
             if free(x, z)]
    while spots and floor and len(spots) < 4:
        away = [min(np.hypot(x - a, z - b) for a, b in spots) for x, z in floor]
        if max(away) < 1.5:
            break
        spots.append([round(float(v), 2) for v in floor[int(np.argmax(away))]])
    if not spots:
        spots = [[round(float(v), 2) for v in path[0]]]
    f = c2r[0][:3, 2]
    return spots[:7], {"x": spots[0][0], "z": spots[0][1],
                       "yaw": round(float(np.arctan2(-f[0], -f[2])), 3)}


def _seen(mesh: RoomMesh, size, cell=0.12) -> int:
    w, h, d = size
    c = mesh.verts[mesh.faces].mean(1)
    # Sample triangles densely enough that large simplified ones still fill their cells.
    tri = mesh.verts[mesh.faces]
    rng = np.random.default_rng(0)
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    pick = rng.choice(len(tri), 200_000, p=area / area.sum())
    b = np.sort(rng.random((len(pick), 2)), 1)
    b = np.stack([b[:, 0], b[:, 1] - b[:, 0], 1 - b[:, 1]], 1)
    c = (tri[pick] * b[:, :, None]).sum(1)
    hit = total = 0
    for axis, at in ((0, -w / 2), (0, w / 2), (2, -d / 2), (2, d / 2), (1, 0), (1, h)):
        o = [a for a in range(3) if a != axis]
        ext = np.array([w, h, d])[o]
        off = np.array([w / 2, 0, d / 2])[o]
        n = np.maximum(1, np.ceil(ext / cell)).astype(int)
        p = ((c[np.abs(c[:, axis] - at) < 0.02][:, o] + off) / ext * n).astype(int)
        p = p[((p >= 0) & (p < n)).all(1)]
        hit += len(np.unique(p[:, 0] * n[1] + p[:, 1]))
        total += n.prod()
    return int(round(100 * hit / total))


def viewer_html(data: dict, glb: bytes) -> str:
    """One file with everything inside: works offline and can be sent as a file (but iPhones need the link)."""
    page = (WEB / "viewer.html").read_text(encoding="utf-8")
    safe = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    parts = {"__TITLE__": "Room in 3D", "__CSS__": (WEB / "viewer.css").read_text("utf-8"),
             "__ROOM__": safe, "__GLB__": base64.b64encode(glb).decode(),
             "__THREE__": (WEB / "three.min.js").read_text("utf-8"),
             "__JS__": (WEB / "viewer.js").read_text("utf-8")}
    out = []
    for piece in re.split(r"(__(?:TITLE|CSS|ROOM|GLB|THREE|JS)__)", page):
        out.append(parts.get(piece, piece))
    return "".join(out)
