"""The check-and-repair loop: does it notice damage, keep what helps and undo what does not?"""
import copy

import numpy as np
import pytest

from roomview.layout import find_layout
from roomview.mesh import build_mesh, room_cameras
from roomview.repair import repair_loop, seen_through
from roomview.tools import RoomTools, ToolError
from tests.synthetic import BED, make_room


@pytest.fixture(scope="module")
def torn():
    """A room whose bed got a wild depth in every frame, as glossy furniture does."""
    good = make_room()
    rec = copy.deepcopy(good)
    room = RoomTools(rec, find_layout(good))
    c2r = room_cameras(rec, room.lay)
    rng = np.random.default_rng(0)
    lo, hi = BED
    for i, d in enumerate(rec.depth):
        h, w = d.shape
        v, u = np.mgrid[:h, :w]
        K = rec.K[i]
        P = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * d, (v + 0.5 - K[1, 2]) / K[1, 1] * d, d], -1)
        P = P @ c2r[i][:3, :3].T + c2r[i][:3, 3]
        bed = ((P > lo - 0.03) & (P < hi + 0.03) & (P[..., 1:2] > 0.03)).all(-1)
        d[bed] *= 1 + 0.35 * rng.random()                # pushed away, differently each time
    return room


def build(room):
    return lambda r: build_mesh(room.rec, room.lay, repairs=r)


def test_a_repair_that_helps_is_kept_and_one_that_hurts_is_undone(torn):
    room = copy.deepcopy(torn)
    lo, hi = BED
    told = []

    def look(pictures, notes, room):
        told.append(list(notes))
        assert len(pictures) == 8 and pictures[0].ndim == 3
        if len(told) == 1:                               # the right box
            room.repairs.boxes = {"Bed": (lo.tolist(), hi.tolist())}
        elif len(told) == 2:                             # tears a hole in the room
            room.repairs.drop = [0, 1, 2, 3, 4]

    mesh, history = repair_loop(room, build(room), look)
    assert [h["kept"] for h in history] == [True, True, False]
    assert history[1]["mismatch"] < history[0]["mismatch"]
    assert set(room.repairs.boxes) == {"Bed"} and room.repairs.drop == []
    assert len(told) == 3 and "undone" in told[2][-1]
    # The bed's top is back where it was: 50 cm above the floor.
    top = mesh.verts[(np.abs(mesh.verts[:, 1] - hi[1]) < 0.03)
                     & (mesh.verts[:, 0] < hi[0]) & (mesh.verts[:, 2] < hi[2])]
    assert len(top) > 50


def test_repairs_of_one_round_are_judged_one_by_one(torn):
    room = copy.deepcopy(torn)
    lo, hi = BED
    told = []

    def look(pictures, notes, room):
        told.append(list(notes))
        if len(told) == 1:                               # one that helps, with some that hurt
            room.repairs.boxes = {"Bed": (lo.tolist(), hi.tolist())}
            room.repairs.drop = [0, 1, 2, 3, 4]

    _, history = repair_loop(room, build(room), look)
    kept = {t["repair"]: t["kept"] for t in history[1]["each"]}
    assert kept.pop("squared up Bed") and len(kept) == 5 and not any(kept.values())
    assert set(room.repairs.boxes) == {"Bed"} and room.repairs.drop == []
    assert "kept" in told[1][-1] and "undone" in told[1][-1]


def test_a_check_that_crashes_leaves_the_room_as_it_was(torn):
    room = copy.deepcopy(torn)

    def look(pictures, notes, room):
        room.repairs.drop = [1]
        raise RuntimeError("no connection")

    mesh, history = repair_loop(room, build(room), look)
    assert room.repairs.drop == [] and len(mesh.faces) > 0
    assert "no connection" in history[-1]["problem"]


def test_a_box_in_empty_space_is_noticed():
    rec = make_room()
    room = RoomTools(rec, find_layout(rec))
    c2r = room_cameras(rec, room.lay)
    assert seen_through(rec, c2r, *BED) < 0.02
    assert seen_through(rec, c2r, [0.2, 0, -1.5], [1.2, 2, -0.5]) > 0.5


def test_repair_tools_refuse_nonsense():
    rec = make_room()
    room = RoomTools(rec, find_layout(rec))
    with pytest.raises(ToolError, match="no whole ceiling fan"):
        room.keep_fan(0)
    with pytest.raises(ToolError, match="too small"):
        room.paint_from(0, 1, 1, 2, 2)
    room.leave_out(1), room.leave_out(2)
    with pytest.raises(ToolError, match="too many"):
        room.leave_out(3)
