import numpy as np
import pytest

from roomview.config import M_TO_FT
from roomview.layout import find_layout
from roomview.mesh import build_mesh, room_cameras
from roomview.pipeline import describe, viewer_html
from roomview.glb import write_glb
from roomview.tools import RoomTools, ToolError
from tests.synthetic import BED, DEPTH, HEIGHT, WIDTH, make_room

TRUE = np.array([WIDTH, HEIGHT, DEPTH])


def pixel(room, frame, p):
    """Where a room point (metres, true scale) appears in a frame, in full-size pixels."""
    s = room.lay.size[1] / HEIGHT
    c2r = room_cameras(room.rec, room.lay)[frame]
    c = np.linalg.inv(c2r) @ np.append(np.array(p) * s, 1)
    K = room.rec.K[frame]
    H, W = room.rec.images[frame].shape[:2]
    h, w = room.rec.depth[frame].shape
    return ((c[0] / c[2] * K[0, 0] + K[0, 2]) / w * W, (c[1] / c[2] * K[1, 1] + K[1, 2]) / h * H,
            c[2])


def frame_seeing(room, *points):
    H, W = room.rec.images[0].shape[:2]
    best = None
    for i in range(len(room.rec.images)):
        px = [pixel(room, i, p) for p in points]
        if all(z > 0.3 and 8 < x < W - 8 and 8 < y < H - 8 for x, y, z in px):
            spread = np.hypot(px[0][0] - px[1][0], px[0][1] - px[1][1])
            if best is None or spread > best[0]:
                best = (spread, i, px)
    assert best, "no virtual frame sees these points"
    return best[1], best[2]


@pytest.fixture(scope="module")
def room():
    rec = make_room(noise=0.01, tilt=0.06)
    return RoomTools(rec, find_layout(rec))


@pytest.mark.parametrize("noise,tilt", [(0, 0), (0.01, 0.1), (0.02, -0.12)])
def test_room_size_is_recovered(noise, tilt):
    rec = make_room(noise=noise, tilt=tilt)
    assert find_layout(rec).size == pytest.approx(TRUE, abs=0.04)


def test_measure_between_points_on_a_wall(room):
    a, b = (WIDTH / 2, 0.5, -1.0), (WIDTH / 2, 0.5, 0.2)
    i, px = frame_seeing(room, a, b)
    got = room.measure(i, *px[0][:2], *px[1][:2])
    assert got["distance_ft"] == pytest.approx(1.2 * M_TO_FT, rel=0.03)
    assert got["both_points_on"] == "right"


def test_references_fix_a_wrong_scale():
    rec = make_room(network_scale=0.9)
    room = RoomTools(rec, find_layout(rec))
    a, b = (WIDTH / 2, 0.5, -1.0), (WIDTH / 2, 0.5, 0.2)
    i, px = frame_seeing(room, a, b)
    room.add_reference("test strip", 1.2 * M_TO_FT, i, *px[0][:2], *px[1][:2], "high")
    s, err = room.scale()
    # One reference is not trusted fully: a single frame can be 6% off.
    assert room.lay.size * s == pytest.approx(TRUE, rel=0.05)
    assert err < 0.10


def test_an_outlier_reference_is_set_aside(room):
    room.found.references.clear()
    a, b = (WIDTH / 2, 0.5, -1.0), (WIDTH / 2, 0.5, 0.2)
    i, px = frame_seeing(room, a, b)
    xy = (*px[0][:2], *px[1][:2])
    for name, factor in (("tile", 1.0), ("door", 1.01), ("wrong idea", 1.5)):
        room.add_reference(name, 1.2 * M_TO_FT * factor, i, *xy, "high")
    assert [r.used for r in room.found.references] == [True, True, False]
    assert room.scale()[0] == pytest.approx(1.0, abs=0.03)
    room.found.references.clear()


def test_two_references_that_disagree_raise_a_warning(room):
    room.found.references.clear()
    a, b = (WIDTH / 2, 0.5, -1.0), (WIDTH / 2, 0.5, 0.2)
    i, px = frame_seeing(room, a, b)
    xy = (*px[0][:2], *px[1][:2])
    room.add_reference("tiles", 1.2 * M_TO_FT, i, *xy, "high")
    out = room.add_reference("odd door", 0.8 * 1.2 * M_TO_FT, i, *xy, "medium")
    assert "disagree" in out["warning"]
    assert all(r.used for r in room.found.references)
    assert room.scale()[1] > 0.08
    room.found.references.clear()


def test_tape_measure_wins():
    rec = make_room(network_scale=0.85)
    room = RoomTools(rec, find_layout(rec))
    room.add_host_measurement("depth", DEPTH * M_TO_FT)
    s, err = room.scale()
    assert room.lay.size * s == pytest.approx(TRUE, rel=0.02)
    assert err < 0.04


def test_taped_walls_get_exactly_the_taped_size():
    rec = make_room(network_scale=1.1)
    room = RoomTools(rec, find_layout(rec))
    room.add_host_measurement("width", 11.0)
    room.add_host_measurement("depth", 15.5)
    assert (room.lay.size * room.stretch())[[0, 2]] * M_TO_FT == pytest.approx([11.0, 15.5])
    before = room.scale()[1]
    room.add_host_measurement("height", 9.0)
    assert room.room_status()["ceiling_height_ft"] == 9.0
    assert room.scale()[1] == 0.01 < before


def test_more_frames_make_the_scale_surer(room):
    from roomview.tools import Reference
    room.found.references = [Reference("tile", 2.0, 2.0, 0.02, view_sigma=0.066, view="0/floor")]
    one = room.scale()[1]
    room.found.references += [Reference("tile", 2.0 * f, 2.0, 0.02, view_sigma=0.066, view=f"{i}/floor")
                              for i, f in enumerate((0.95, 1.05, 0.97, 1.03), 1)]
    assert room.scale()[1] < one
    room.found.references.clear()


def test_impossible_reference_is_refused(room):
    a, b = (WIDTH / 2, 0.5, -1.0), (WIDTH / 2, 0.5, 0.2)
    i, px = frame_seeing(room, a, b)
    with pytest.raises(ToolError, match="too far from"):
        room.add_reference("door", 12, i, *px[0][:2], *px[1][:2], "high")


def test_bed_is_placed_and_viewer_is_written(room):
    lo, hi = BED
    corners = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    i, _ = frame_seeing(room, corners[2], corners[6])
    px = np.array([pixel(room, i, c)[:2] for c in corners])
    H, W = room.rec.images[i].shape[:2]
    x1, y1 = np.clip(px.min(0), 0, [W - 1, H - 1])
    x2, y2 = np.clip(px.max(0), 0, [W - 1, H - 1])
    room.mark("object", "Bed", i, x1, y1, x2, y2)
    assert room.found.items[0].size[1] == pytest.approx(0.5, abs=0.08)

    mesh = build_mesh(room.rec, room.lay)
    mesh.verts = mesh.verts * room.stretch()
    data = describe(room, mesh)
    assert data["unseen"] == []
    assert data["seen_pct"] > 60
    glb = write_glb(mesh, 1.0)
    assert glb[:4] == b"glTF"
    data["summary"] = "</script><b>x"
    html = viewer_html(data, glb)
    assert "</script><b>x" not in html and "__GLB__" not in html


def test_marking_from_two_frames_joins_the_boxes(room):
    from roomview.tools import Item
    room.found.items = [Item("window", "Window", "far", [0, 1, 0], [1, 1, 0],
                             {99: ([-1.0, 0.5, -DEPTH / 2], [0.0, 1.5, -DEPTH / 2])})]
    room._on_wall = lambda *a: ("far", np.array([-0.4, 0.6, -DEPTH / 2]),
                                np.array([0.8, 1.6, -DEPTH / 2]))
    room.mark("window", "Window", 0, 1, 1, 50, 50)
    assert len(room.found.items) == 1
    assert np.allclose(room.found.items[0].size, [1.8, 1.1, 0], atol=0.01)
    room.mark("window", "Window", 0, 1, 1, 50, 50)               # same frame again: no change
    assert np.allclose(room.found.items[0].size, [1.8, 1.1, 0], atol=0.01)


def test_a_window_filmed_from_outside_the_doorway_is_on_the_far_wall():
    rec = make_room()
    lay = find_layout(rec)
    c2r = room_cameras(rec, lay)
    i = int(np.argmin(c2r[:, 2, 2]))                     # the frame that looks most at the far wall
    rec.c2w[i, :3, 3] += lay.R.T @ [0, 0, lay.size[2] / 2 + 0.3 - c2r[i, 2, 3]]
    H, W = rec.images[i].shape[:2]
    box = 0.45 * W, 0.45 * H, 0.55 * W, 0.55 * H
    assert RoomTools(rec, lay).mark("window", "Window", i, *box)["wall"] == "far"
