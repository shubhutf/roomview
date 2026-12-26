"""The measuring tools. Claude decides *what* to measure; the geometry here does the measuring.

The same tools are used three ways: by the API agent (agent.py), from the command line
(`python -m roomview tool ...`), and by the tests. Every number shown to a renter comes from
this file, never from a language model.
"""
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .config import M_TO_FT
from .layout import SIDES, Layout, find_layout
from .mesh import _fans, room_cameras
from .reconstruct import Reconstruction
from .repair import Repairs, seen_through

# From six scanned rooms and one phone video, see eval/RESULTS.md.
NETWORK_SIGMA = 0.10        # typical error of the depth network's own scale
CAMERA_CM = 0.10            # typical error of a camera position, metres. On the phone video the
                            # same floor tile came out 6% different from frame to frame.
SHAPE_SIGMA = 0.025         # typical error of one wall when the overall scale is perfect
SURE = {"high": 0.02, "medium": 0.04, "low": 0.08}


def feet(x: float) -> str:
    inches = round(x * 12)
    return f"{inches // 12}'{inches % 12}\""


@dataclass
class Reference:
    object: str
    known_ft: float
    measured_ft: float        # with the network's scale, before correction
    sigma: float
    source: str = "agent"     # "host" for a tape measurement, "tiles" for floor tiles counted
                              # wall to wall, "object" for a height read off a known object
    view_sigma: float = 0.0   # error from the camera position, shared by everything measured
    view: str = ""            # in the same view: same frame, same surface
    used: bool = True
    axis: int | None = None   # a size of the room itself: 0 width, 1 height, 2 length

    @property
    def factor(self) -> float:
        return self.known_ft / self.measured_ft


@dataclass
class Item:
    kind: str                 # "object", "door", "window", "opening"
    label: str
    wall: str | None
    centre: list[float]       # room metres, unscaled
    size: list[float]         # x, y, z extent, unscaled metres
    parts: dict = field(default_factory=dict)   # frame -> corners seen there


@dataclass
class Findings:
    references: list[Reference] = field(default_factory=list)
    items: list[Item] = field(default_factory=list)
    room_type: str = "Room"
    summary: str = ""
    visit_checks: list[str] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    agent: str = "none"


class ToolError(ValueError):
    """A message Claude can act on."""


class RoomTools:
    def __init__(self, rec: Reconstruction, lay: Layout):
        self.rec, self.lay = rec, lay
        self.found = Findings()
        self.repairs = Repairs()

    # ---- scale ---------------------------------------------------------------------------
    def network_sigma(self) -> float:
        s = self.rec.scale_samples
        spread = 1.4826 * np.median(np.abs(s - 1)) if len(s) else 0.1
        return float(np.hypot(NETWORK_SIGMA, spread / np.sqrt(max(len(s), 1))))

    def scale(self) -> tuple[float, float]:
        """Correction factor on the network's metres, and its relative uncertainty.

        Each estimate votes in proportion to how certain it is. With three or more references,
        one that disagrees strongly with the rest is set aside. With two there is no telling
        which is wrong, so both count and the uncertainty grows instead.
        """
        refs = self.found.references
        for r in refs:
            r.used = True
        host = [r for r in refs if r.source == "host"]
        if host:                                         # a tape measure beats everything
            taped = {r.axis for r in host}               # but only for the sides it measured
            for r in refs:
                r.used = r.source == "host" or (r.axis is not None and r.axis not in taped)
        while True:
            use = [r for r in refs if r.used]
            logs = np.array([np.log(r.factor) for r in use] + ([] if host else [0.0]))
            # Five tiles in one view are one opinion about the camera, not five.
            views = [sum(q.view == r.view for q in use) for r in use]
            sig = np.array([np.hypot(r.sigma, r.view_sigma * np.sqrt(n))
                            for r, n in zip(use, views)] + ([] if host else [self.network_sigma()]))
            w = 1 / sig ** 2
            mean = float((w * logs).sum() / w.sum())
            if len(use) < 3 or host:
                break
            n = len(use)
            order = np.argsort(logs[:n])                 # weighted median of the references
            half = np.cumsum(w[order]) >= w[:n].sum() / 2
            centre = logs[order[int(np.argmax(half))]]
            off = np.abs(logs[:n] - centre) / np.hypot(sig[:n], 0.03)
            worst = int(np.argmax(off))
            if off[worst] < 2.5:
                break
            use[worst].used = False
        chi2 = float((w * (logs - mean) ** 2).sum() / max(len(logs) - 1, 1))
        err = float(np.sqrt(1 / w.sum()) * np.sqrt(max(1.0, chi2)))
        if 1 < len(use) < 4 and np.ptp(logs[:len(use)]) > 0.1:   # unresolved disagreement
            err = max(err, float(np.ptp(logs[:len(use)]) / 2))
        if len({r.axis for r in host}) == 3:             # every wall was measured by hand
            return float(np.exp(mean)), 0.01
        return float(np.exp(mean)), float(np.hypot(err, SHAPE_SIGMA))

    def stretch(self) -> np.ndarray:
        """Correction for width, height and length. The same for all three, except that a
        side measured by tape gets exactly the taped size, and a side measured by counting tiles
        or with a known object gets that size."""
        out = np.full(3, self.scale()[0])
        ceiling, fix = getattr(self, "height_fix", (None, 1.0))      # see settle.height_fix
        if ceiling is not None and ceiling == self.lay.chosen["ceiling"]:
            out[1] *= fix
        for axis in range(3):
            own = [r for r in self.found.references if r.axis == axis and r.used]
            if own:
                w = [1 / r.sigma ** 2 for r in own]
                out[axis] = float(np.exp(np.average([np.log(r.factor) for r in own], weights=w)))
        return out

    # ---- geometry helpers ----------------------------------------------------------------
    def _cam(self, i: int):
        if not 0 <= i < len(self.rec.images):
            raise ToolError(f"frame must be 0..{len(self.rec.images) - 1}")
        return room_cameras(self.rec, self.lay)[i], self.rec.K[i], self.rec.depth[i]

    def _ray(self, i, x, y):
        """Ray for a pixel given in full-size frame coordinates."""
        c2r, K, d = self._cam(i)
        H, W = self.rec.images[i].shape[:2]
        if not (0 <= x <= W and 0 <= y <= H):            # the far edge itself is fine
            raise ToolError(f"point ({x},{y}) is outside the {W}x{H} frame")
        h, w = d.shape
        u, v = x / W * w, y / H * h
        ray = c2r[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
        return c2r[:3, 3], ray, int(np.clip(u, 0, w - 1)), int(np.clip(v, 0, h - 1))

    def _planes(self):
        w, height, d = self.lay.size
        at = {"left": -w / 2, "right": w / 2, "far": -d / 2, "door": d / 2,
              "floor": 0.0, "ceiling": height}
        return {s: (SIDES[s][0], at[s]) for s in SIDES}

    def _point(self, i, x, y):
        o, ray, u, v = self._ray(i, x, y)
        d = self.rec.depth[i]
        patch = d[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3]
        near = np.percentile(patch, 25)                  # at an edge, trust the object in front
        return o + ray * float(np.median(patch[np.abs(patch - near) < 0.05 * near + 0.02]))

    def _shared_plane(self, pts) -> str | None:
        best = None
        for side, (axis, at) in self._planes().items():
            gap = max(abs(p[axis] - at) for p in pts)
            if gap < 0.15 and (best is None or gap < best[1]):
                best = (side, gap)
        return best and best[0]

    def _measure_raw(self, i, x1, y1, x2, y2):
        a, b = self._point(i, x1, y1), self._point(i, x2, y2)
        side = self._shared_plane([a, b])
        if side:      # on a flat surface, intersecting rays with it is steadier than raw depth
            axis, at = self._planes()[side]
            hits = []
            for x, y in ((x1, y1), (x2, y2)):
                o, ray, *_ = self._ray(i, x, y)
                hits.append(o + ray * ((at - o[axis]) / ray[axis]))
            a, b = hits
        return a, b, side

    # ---- tools ---------------------------------------------------------------------------
    def contact_sheet(self) -> np.ndarray:
        n = len(self.rec.images)
        cols = 4 if self.rec.images[0].shape[1] > self.rec.images[0].shape[0] else 6
        cw = 1440 // cols
        ch = round(cw * self.rec.images[0].shape[0] / self.rec.images[0].shape[1])
        sheet = np.full((int(np.ceil(n / cols)) * ch, cols * cw, 3), 255, np.uint8)
        for k, im in enumerate(self.rec.images):
            r, c = divmod(k, cols)
            t = cv2.resize(im, (cw, ch), interpolation=cv2.INTER_AREA)
            cv2.rectangle(t, (0, 0), (44, 24), (0, 0, 0), -1)
            cv2.putText(t, str(k), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            sheet[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = t
        return sheet

    def view_frame(self, frame: int) -> np.ndarray:
        self._cam(frame)
        return self.rec.images[frame]

    def room_status(self) -> dict:
        s, err = self.scale()
        w, h, d = self.lay.size * self.stretch() * M_TO_FT
        walls = {}
        for side in SIDES:
            walls[side] = {
                "using": self.lay.chosen[side],
                "candidates": [
                    {"id": k, "distance_from_room_centre_ft":
                        round(abs(c.offset - (self.lay.lo + self.lay.hi)[SIDES[side][0]] / 2)
                              * s * M_TO_FT, 1),
                     "area_seen_sqft": round(c.area * (s * M_TO_FT) ** 2),
                     "seen_beyond_it_sqft": round(c.beyond * (s * M_TO_FT) ** 2)}
                    for k, c in enumerate(self.lay.candidates[side])]}
        return {"width_left_to_right_ft": round(w, 2), "depth_door_to_far_wall_ft": round(d, 2),
                "ceiling_height_ft": round(h, 2), "scale_uncertainty_percent": round(err * 100, 1),
                "surfaces": walls, "notes": self.lay.notes,
                "references": [asdict(r) for r in self.found.references]}

    def measure(self, frame: int, x1: float, y1: float, x2: float, y2: float) -> dict:
        a, b, side = self._measure_raw(frame, x1, y1, x2, y2)
        dist = float(np.linalg.norm((a - b) * self.stretch())) * M_TO_FT
        return {"distance_ft": round(dist, 2), "distance": feet(dist),
                "both_points_on": side or "no single wall, floor or ceiling (less precise)"}

    def add_reference(self, object: str, known_ft: float, frame: int, x1: float, y1: float,
                      x2: float, y2: float, confidence: str, source: str = "agent") -> dict:
        if confidence not in SURE:
            raise ToolError("confidence must be high, medium or low")
        if not 0.2 <= known_ft <= 40:
            raise ToolError("known_ft must be between 0.2 and 40")
        a, b, side = self._measure_raw(frame, x1, y1, x2, y2)
        measured = float(np.linalg.norm(a - b)) * M_TO_FT
        if measured < 0.15:
            raise ToolError("the two points are almost at the same place")
        # Pixel precision limits short references; depth noise limits off-plane ones.
        px = np.hypot(x2 - x1, y2 - y1)
        sigma = float(np.sqrt(SURE[confidence] ** 2 + (3 / px) ** 2 + (0 if side else 0.05) ** 2))
        eye = self._cam(frame)[0][:3, 3]
        if side:
            axis, at = self._planes()[side]
            away = abs(eye[axis] - at)
        else:
            away = np.linalg.norm((a + b) / 2 - eye)
        ref = Reference(object, known_ft, measured, sigma, source,
                        CAMERA_CM / max(float(away), 0.3), f"{frame}/{side}")
        if not 0.5 < ref.factor < 2:
            raise ToolError(
                f"{object} measures {measured:.2f} ft here, too far from {known_ft} ft to be the "
                "same thing. Check the points or what the object really is.")
        self.found.references.append(ref)
        return self._after_scale(ref)

    def add_host_measurement(self, what: str, known_ft: float) -> dict:
        """A tape measurement of the room itself: 'width', 'depth' or 'height'."""
        k = {"width": 0, "height": 1, "depth": 2}[what]
        ref = Reference(f"Tape measure: room {what}", known_ft,
                        float(self.lay.size[k]) * M_TO_FT, 0.01, "host", axis=k)
        self.found.references = [r for r in self.found.references
                                 if not (r.source == "host" and r.axis == k)]
        self.found.references.append(ref)
        return self._after_scale(ref)

    def count_tiles(self, tile_cm: float) -> dict:
        """Count square floor tiles from wall to wall. `tile_cm` is one tile with its gap."""
        if not 20 <= tile_cm <= 130:
            raise ToolError("tile_cm must be between 20 and 130")
        from . import tiles
        size = tile_cm / 100
        if getattr(self, "_rows", (None,))[0] != tile_cm:
            self._rows = tile_cm, tiles.rows(self.rec, self.lay, size)
            # The path walked along the video keeps rows of tiles together better than the
            # cameras after the fine alignment, which only wants pictures to match.
            walk, self._walk = getattr(self.rec, "walk", None), None
            if walk is not None:
                lay = find_layout(walk)
                self._walk = dict(self.lay.chosen), walk, lay, tiles.rows(walk, lay, size)
        got = tiles.count(self.rec, self.lay, size, self._rows[1])
        if self._walk and self._walk[0] == self.lay.chosen:      # it knows no other walls
            for axis, n in tiles.count(self._walk[1], self._walk[2], size, self._walk[3]).items():
                if axis not in got or n["sigma"] < got[axis]["sigma"]:
                    got[axis] = n
        self.found.references = [r for r in self.found.references if r.source != "tiles"]
        self.tile_cm, out = tile_cm, {}
        for axis, name in ((0, "width"), (2, "length")):
            if axis not in got:
                out[name] = "not counted: no row of photos shows the tiles at both walls"
                continue
            n, sigma = got[axis]["tiles"], float(np.hypot(got[axis]["sigma"], 0.008))
            ref = Reference(f"{n:.1f} floor tiles across the {name}", n * size * M_TO_FT,
                            float(self.lay.size[axis]) * M_TO_FT, sigma, "tiles",
                            view=f"tiles {name}", axis=axis)
            # Being one whole tile out is the likely mistake, and the model is never that wrong
            # in one direction only.
            if abs(np.log(ref.factor)) > 0.25:
                out[name] = f"not used: {n:.1f} tiles does not fit the 3D model at all"
                continue
            self.found.references.append(ref)
            out[name] = {"tiles": round(n, 2), "size": feet(ref.known_ft),
                         "uncertainty_percent": round(100 * sigma, 1),
                         "frames": got[axis]["frames"]}
        self.scale()
        used = [r.factor for r in self.found.references if r.source == "tiles"]
        if len(used) == 2 and max(used) / min(used) > 1 + 0.7 / min(
                q["tiles"] for q in got.values()):
            self.found.references = [r for r in self.found.references if r.source != "tiles"]
            return {"width": "not used", "length": "not used", "warning":
                    "the two counts do not fit one room; a tile was probably missed"}
        return out

    def wall_height_from_object(self, object: str, known_cm: float, frame: int, x1: float,
                                y1: float, x2: float, y2: float, foot_x: float, foot_y: float,
                                top_x: float, top_y: float) -> dict:
        """Height of a wall from something of known size on it, both seen in one photo.

        Whatever is wrong with the camera's place in that photo is wrong for both, so it
        cancels out."""
        if not 5 <= known_cm <= 250:
            raise ToolError("known_cm must be between 5 and 250")
        wall = {k: v for k, v in self._planes().items() if k not in ("floor", "ceiling")}
        near = {k: abs(self._point(frame, (x1 + x2) / 2, (y1 + y2) / 2)[a] - at)
                for k, (a, at) in wall.items()}
        side = min(near, key=near.get)
        if near[side] > 0.35:
            raise ToolError("that object is not on or against a wall in this frame")
        axis, at = wall[side]

        def on(x, y):
            o, ray, *_ = self._ray(frame, x, y)
            t = (at - o[axis]) / ray[axis] if abs(ray[axis]) > 1e-6 else -1
            if t <= 0:
                raise ToolError("a point does not land on that wall")
            return o + ray * t

        thing = float(np.linalg.norm(on(x1, y1) - on(x2, y2)))
        foot, top = on(foot_x, foot_y), on(top_x, top_y)
        across = 2 if axis == 0 else 0
        if abs(foot[across] - top[across]) > 0.6:
            raise ToolError("the foot and top points must be one above the other")
        px = float(np.hypot(x2 - x1, y2 - y1))
        if px < 40 or thing < 0.03:
            raise ToolError("the object is too small in this frame; use its longer side, or a "
                            "frame that is closer")
        high = float(top[1] - foot[1]) * known_cm / 100 / thing
        now = float(self.lay.size[1])
        ref = Reference(f"Wall height from the {object}, frame {frame}", high * M_TO_FT,
                        now * M_TO_FT, float(np.hypot(0.015, 1.5 / px)), "object",
                        view=f"object {frame}", axis=1)
        s = self.scale()[0]
        if abs(np.log(ref.factor / s)) > 0.2:
            raise ToolError(f"that gives a wall {feet(high * M_TO_FT)} high, too far from the 3D "
                            "model. Check the points, and that the foot and the top are visible.")
        # The object also says how big the room is; the tiles say it too. They should agree.
        others = [r for r in self.found.references if r.source in ("tiles", "host") and r.axis != 1]
        apart = 0.0
        if others:
            apart = abs(float(np.log(known_cm / 100 / thing)
                              - np.mean([np.log(r.factor) for r in others])))
            if apart > 0.1:
                ref.sigma = max(ref.sigma, apart / 2)
        # Its left and right edge in one photo are two readings, so both are kept.
        self.found.references.append(ref)
        out = {"wall": side, "wall_height": feet(high * M_TO_FT), **self._after_scale(ref)}
        if apart > 0.1:
            out["warning"] = (f"the {object} and the tiles or tape disagree by {apart:.0%}; check "
                              "the points, or measure in another frame")
        return out

    def _after_scale(self, ref: Reference) -> dict:
        s, err = self.scale()
        f = [r.factor for r in self.found.references if r.used]
        extra = {}
        if 1 < len(f) < 4 and max(f) / min(f) > 1.1:
            extra["warning"] = (
                f"Your references disagree by {100 * (max(f) / min(f) - 1):.0f}%, so at least one "
                "assumed size or frame is off. Measure in more frames, and a different kind of object.")
        return {**extra, "measured_before_correction_ft": round(ref.measured_ft, 2),
                "implies_scale_factor": round(ref.factor, 3), "accepted": ref.used,
                "combined_scale_factor": round(s, 3), "uncertainty_percent": round(err * 100, 1),
                "all_references": [[r.object, round(r.factor, 3),
                                    "used" if r.used else "set aside"]
                                   for r in self.found.references]}

    def remove_reference(self, object: str) -> dict:
        before = len(self.found.references)
        self.found.references = [r for r in self.found.references if r.object != object]
        if len(self.found.references) == before:
            raise ToolError("no reference with that name")
        return {"combined_scale_factor": round(self.scale()[0], 3)}

    def choose_surface(self, side: str, candidate: int, reason: str) -> dict:
        if side not in SIDES:
            raise ToolError(f"side must be one of {list(SIDES)}")
        if not 0 <= candidate < len(self.lay.candidates[side]):
            raise ToolError(f"{side} has {len(self.lay.candidates[side])} candidates")
        if self.found.items:
            raise ToolError("choose surfaces before marking items: positions would shift")
        old = self.lay.chosen[side]
        self.lay.chosen[side] = candidate
        if (self.lay.size < 0.8).any():
            self.lay.chosen[side] = old
            raise ToolError("that would make the room thinner than 80 cm")
        self.found.log.append(f"Moved the {side} surface from {old} to {candidate}: {reason}")
        axis = SIDES[side][0]
        for r in self.found.references:                  # the size stays, the model changed
            if r.axis == axis:
                r.measured_ft = float(self.lay.size[axis]) * M_TO_FT
        if axis != 1 and any(r.source == "tiles" for r in self.found.references):
            self.count_tiles(self.tile_cm)               # to the new wall
        s = self.stretch() * M_TO_FT
        return dict(zip(("width_ft", "height_ft", "depth_ft"), (self.lay.size * s).round(2)
                        .tolist()))

    def mark(self, kind: str, label: str, frame: int, x1: float, y1: float, x2: float,
             y2: float) -> dict:
        """Box in a frame -> a sized item in the room. Marking the same label from another
        frame extends it, for things no single frame shows whole."""
        if kind not in ("object", "door", "window", "opening"):
            raise ToolError("kind must be object, door, window or opening")
        x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
        s = self.stretch() * M_TO_FT
        half = np.array([self.lay.size[0] / 2, 0, self.lay.size[2] / 2])
        if kind == "object":
            lo, hi = self._object_box(frame, x1, y1, x2, y2)
            wall = None
        else:
            wall, lo, hi = self._on_wall(frame, x1, y1, x2, y2)
        lo = np.maximum(lo, [-half[0], 0, -half[2]])
        hi = np.minimum(hi, [half[0], self.lay.size[1], half[2]])
        before = next((it for it in self.found.items if it.label == label), None)
        parts = {frame: (lo.tolist(), hi.tolist())}
        if before and before.kind == kind and before.wall == wall:
            parts = {**before.parts, **parts}
            lo = np.min([a for a, _ in parts.values()], 0)
            hi = np.max([b for _, b in parts.values()], 0)
        size = hi - lo
        if (np.sort(size)[1:] < 0.05).any():
            raise ToolError("nothing solid found in that box; try another frame")
        self.found.items = [it for it in self.found.items if it.label != label]
        self.found.items.append(Item(kind, label, wall, ((lo + hi) / 2).tolist(), size.tolist(),
                                     parts))
        f = size * s
        if wall:
            across = f[2] if wall in ("left", "right") else f[0]
            return {"wall": wall, "width": feet(across), "height": feet(f[1])}
        return {"left_to_right": feet(f[0]), "height": feet(f[1]), "door_to_far": feet(f[2])}

    def _on_wall(self, frame, x1, y1, x2, y2):
        o, ray, *_ = self._ray(frame, (x1 + x2) / 2, (y1 + y2) / 2)
        walls = {k: v for k, v in self._planes().items() if k not in ("floor", "ceiling")}
        w, height, d = self.lay.size
        best = None
        for side, (axis, at) in walls.items():
            # A wall is seen from inside only. A video that starts in the doorway looks through
            # the door wall first, from behind.
            if ray[axis] * at < 1e-6:
                continue
            t = (at - o[axis]) / ray[axis]
            p = o + ray * t
            other = 2 if axis == 0 else 0
            if t > 0.1 and abs(p[other]) <= (d if axis == 0 else w) / 2 + 0.3 \
                    and (best is None or t < best[1]):
                best = (side, t)
        if best is None:
            raise ToolError("that box does not land on any wall")
        side = best[0]
        axis, at = walls[side]
        P = []
        for x, y in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
            o, ray, *_ = self._ray(frame, x, y)
            t = (at - o[axis]) / ray[axis]
            if t < 0:
                raise ToolError("the box wraps around a corner; pick a more frontal frame")
            P.append(o + ray * t)
        P = np.array(P)
        lo, hi = np.sort(P, 0)[:2].mean(0), np.sort(P, 0)[2:].mean(0)
        lo[axis] = hi[axis] = at
        return side, lo, hi

    def _object_box(self, frame, x1, y1, x2, y2):
        c2r, K, d = self._cam(frame)
        H, W = self.rec.images[frame].shape[:2]
        h, w = d.shape
        u0, u1 = int(x1 / W * w), max(int(x2 / W * w), int(x1 / W * w) + 1)
        v0, v1 = int(y1 / H * h), max(int(y2 / H * h), int(y1 / H * h) + 1)
        v, u = np.mgrid[v0:min(v1, h), u0:min(u1, w)]
        z = d[v, u]
        P = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
        P = P.reshape(-1, 3) @ c2r[:3, :3].T + c2r[:3, 3]
        keep = np.ones(len(P), bool)                     # drop wall, floor, ceiling behind it
        for axis, at in self._planes().values():
            keep &= np.abs(P[:, axis] - at) > 0.06
        zf = z.ravel()
        if keep.sum() < 30:
            raise ToolError("only wall or floor found in that box")
        near = np.percentile(zf[keep], 30)
        keep &= zf < near * 1.6 + 0.4
        P = P[keep]
        lo, hi = np.percentile(P, 3, axis=0), np.percentile(P, 97, axis=0)
        if lo[1] < 0.45:                                 # stands on the floor
            lo[1] = 0.0
        return lo, hi

    # ---- repairs, chosen after looking at the finished room --------------------------------
    def keep_fan(self, frame: int) -> dict:
        self._cam(frame)
        size = {}
        for p in _fans(self.rec.depth, self.rec.K, room_cameras(self.rec, self.lay),
                       self.lay.size[1], self.rec.images):
            size[p["i"]] = size.get(p["i"], 0) + len(p["u"])
        if frame not in size:
            raise ToolError(f"no whole ceiling fan found in frame {frame}; frames with one: "
                            f"{sorted(size) or 'none'}")
        self.repairs.fan = frame
        return {"fan_from_frame": frame, "other_frames_with_it": sorted(set(size) - {frame})}

    def square_up(self, label: str, frame: int, x1, y1, x2, y2, touches: list[str]) -> dict:
        lo, hi = self._object_box(frame, min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        item = next((i for i in self.found.items if i.label == label), None)
        if item and item.kind == "object":               # seen from more sides already
            c, z = np.array(item.centre), np.array(item.size)
            lo, hi = np.minimum(lo, c - z / 2), np.maximum(hi, c + z / 2)
        w, h, d = self.lay.size
        for side in touches:
            if side not in ("left", "right", "far", "door"):
                raise ToolError("touches must be from left, right, far, door")
            axis = SIDES[side][0]
            at = {"left": -w / 2, "right": w / 2, "far": -d / 2, "door": d / 2}[side]
            if at < 0:
                lo[axis] = at
            else:
                hi[axis] = at
        lo = np.maximum(lo, [-w / 2, 0, -d / 2])
        hi = np.minimum(hi, [w / 2, h, d / 2])
        size = hi - lo
        if size.min() < 0.1 or size[0] * size[2] > 0.4 * w * d:
            raise ToolError("that box is too thin or fills too much of the room; box only the "
                            "object, or use another frame")
        through = seen_through(self.rec, room_cameras(self.rec, self.lay), lo, hi)
        if through > 0.25:
            raise ToolError(f"{through:.0%} of the views into that box see what is behind it, so it "
                            "is not solid there; check the edges and the walls it touches")
        self.repairs.boxes = {**self.repairs.boxes, label: (lo.tolist(), hi.tolist())}
        f = size * self.stretch() * M_TO_FT
        return {"left_to_right": feet(f[0]), "height": feet(f[1]), "door_to_far": feet(f[2])}

    def leave_out(self, frame: int) -> dict:
        self._cam(frame)
        drop = sorted({*self.repairs.drop, frame})
        if len(drop) > len(self.rec.images) // 6:
            raise ToolError("too many frames left out already; use another repair")
        self.repairs.drop = drop
        return {"left_out": drop}

    def paint_from(self, frame: int, x1, y1, x2, y2) -> dict:
        self._cam(frame)
        H, W = self.rec.images[frame].shape[:2]
        x1, x2 = sorted(float(np.clip(x / W, 0, 1)) for x in (x1, x2))
        y1, y2 = sorted(float(np.clip(y / H, 0, 1)) for y in (y1, y2))
        if (x2 - x1) * (y2 - y1) < 0.01:
            raise ToolError("that area is too small")
        self.repairs.paint = [*self.repairs.paint, (frame, x1, y1, x2, y2)]
        return {"painted_from": frame}

    def finish(self, room_type: str, summary: str, visit_checks: list[str]) -> dict:
        self.found.room_type = room_type
        self.found.summary = summary
        self.found.visit_checks = list(visit_checks)[:5]
        return {"saved": True}
