"""Counting floor tiles wall to wall, in a made-up room whose tiles are known exactly."""
import cv2
import numpy as np
import pytest

from roomview import tiles
from roomview.config import M_TO_FT
from roomview.layout import find_layout
from roomview.mesh import room_cameras
from roomview.reconstruct import Reconstruction
from roomview.tools import RoomTools, ToolError
from tests.synthetic import _look

W, H, D, TILE = 3.4, 2.7, 3.9, 0.605
AT = np.array([0.21, 0.37])                     # where the first tile line is, metres from a corner


def floor_picture(rng, px=250):
    """Pale tiles with faint speckles and thin grey gaps, like a real vitrified floor."""
    h, w = int(D * px), int(W * px)
    im = 205 + 7 * cv2.GaussianBlur(rng.standard_normal((h, w)), (0, 0), 1.6) / 0.17
    for axis, size in ((1, W), (0, D)):
        for at in np.arange(AT[1 - axis], size, TILE):
            k = int(at * px)
            im[(slice(None), slice(k, k + 1)) if axis == 1 else slice(k, k + 1)] = 120
    return np.clip(im, 0, 255).astype(np.float32), px


def tiled_room(rows=True, seed=0) -> RoomTools:
    """Eight photos of the walls, then a walk along one row of tiles each way."""
    rng = np.random.default_rng(seed)
    floor, px = floor_picture(rng)
    h, w, big, focal = 160, 120, 5, 105.0
    K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]])
    poses = [_look([0.3 * np.sin(a), 1.5, 0.3 * np.cos(a)], a, p)
             for a, p in zip(np.arange(8) * np.pi / 4, [-.35, .35] * 4)]
    if rows:
        poses += [_look([x, 1.3, 0.2], np.pi / 2, -1.25) for x in np.linspace(1.0, -1.0, 6)]
        poses += [_look([0.1, 1.3, z], 0, -1.25) for z in np.linspace(1.2, -1.25, 6)]
        poses += [_look([-1.15, 1.3, 0.2], np.pi / 2, -1.0), _look([1.15, 1.3, 0.2], -np.pi / 2, -1.0),
                  _look([0.1, 1.3, -1.4], 0, -1.0), _look([0.1, 1.3, 1.4], np.pi, -1.0)]
        order = [*range(8), 21, *range(8, 14), 20, 23, *range(14, 20), 22]
        poses = [poses[i] for i in order]
    lo, hi = np.array([-W / 2, 0, -D / 2]), np.array([W / 2, H, D / 2])

    def cast(T, height, width, f):
        u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
        d = np.stack([(u - width / 2) / f, (v - height / 2) / f, np.ones_like(u)], -1) @ T[:3, :3].T
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(d > 0, (hi - T[:3, 3]) / d, (lo - T[:3, 3]) / d)
        t = np.where(np.isfinite(t), t, np.inf)
        return t.min(-1), t.argmin(-1), T[:3, 3] + d * t.min(-1)[..., None]

    images, depth, seen = [], [], []
    for T in poses:
        t, _, _ = cast(T, h, w, focal)
        _, axis, p = cast(T, h * big, w * big, focal * big)
        im = np.where(axis == 0, 170.0, np.where(axis == 2, 150.0, 235.0)).astype(np.float32)
        m = (axis == 1) & (p[..., 1] < 0.01)
        im[m] = cv2.remap(floor, ((p[..., 0] + W / 2) * px - 0.5).astype(np.float32),
                          ((p[..., 2] + D / 2) * px - 0.5).astype(np.float32), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)[m]
        images.append(np.repeat(np.clip(im, 0, 255).astype(np.uint8)[..., None], 3, 2))
        off = np.eye(4)                                  # the network misplaces every camera a bit
        off[:3, :3] = cv2.Rodrigues(rng.normal(0, 0.012, 3))[0]
        off[:3, 3] = rng.normal(0, 0.02, 3)
        depth.append(t * (1 + rng.normal(0, 0.015)))
        seen.append(T @ off)
    depth, seen = np.array(depth), np.array(seen)
    seen[:, :3, 3] *= 1.06                               # and thinks the room is 6% bigger
    rec = Reconstruction(images, depth * 1.06, np.ones_like(depth), np.tile(K, (len(poses), 1, 1)),
                         seen, 1 + 0.03 * rng.standard_normal(6))
    return RoomTools(rec, find_layout(rec))


@pytest.fixture(scope="module")
def room():
    return tiled_room()


def test_counting_tiles_gives_the_real_width_and_length(room):
    room.found.references.clear()
    before = room.lay.size * room.stretch()
    out = room.count_tiles(TILE * 100)
    assert out["width"]["tiles"] == pytest.approx(W / TILE, abs=0.12)
    assert out["length"]["tiles"] == pytest.approx(D / TILE, abs=0.12)
    size = room.lay.size * room.stretch()
    assert size[[0, 2]] == pytest.approx([W, D], rel=0.02)
    assert np.abs(before[[0, 2]] / [W, D] - 1).max() > 0.03       # it was needed
    assert room.scale()[1] < 0.06


def test_a_tape_measure_beats_the_tiles_on_its_own_side(room):
    room.found.references.clear()
    room.count_tiles(TILE * 100)
    room.add_host_measurement("width", 11.0)
    got = room.lay.size * room.stretch()
    assert got[0] * M_TO_FT == pytest.approx(11.0)
    assert got[2] == pytest.approx(D, rel=0.02)


def test_moving_a_wall_keeps_the_taped_size(room):
    room.found.references.clear()
    room.add_host_measurement("width", 11.0)
    side, old = "left", room.lay.chosen["left"]
    room.lay.candidates[side].append(type(room.lay.candidates[side][old])(
        **{**vars(room.lay.candidates[side][old]), "offset": room.lay.offset(side) + 0.4}))
    try:
        room.choose_surface(side, len(room.lay.candidates[side]) - 1, "test")
        assert (room.lay.size * room.stretch())[0] * M_TO_FT == pytest.approx(11.0)
    finally:
        room.lay.chosen[side] = old
        room.lay.candidates[side].pop()


def test_rows_that_share_no_tile_are_joined_by_where_the_cameras_stood():
    room = tiled_room(rows=False)
    out = room.count_tiles(TILE * 100)
    assert out["width"]["tiles"] == pytest.approx(W / TILE, abs=0.15)
    assert "not counted" in out["length"]                # nothing shows the floor at both ends


def test_a_cupboard_before_the_wall_is_not_the_wall():
    room = tiled_room()
    side = "left"
    wall = room.lay.candidates[side][room.lay.chosen[side]]
    front = type(wall)(**{**vars(wall), "offset": wall.offset + 0.55})
    room.lay.candidates[side].append(front)
    assert tiles._fronts(room.lay, side) == [wall.offset, front.offset]
    out = room.count_tiles(TILE * 100)                   # the floor still reaches the wall here
    assert out["width"]["tiles"] == pytest.approx(W / TILE, abs=0.12)


def test_a_photo_at_the_wrong_height_does_not_count(room):
    room.count_tiles(TILE * 100)
    group = max(room._rows[1], key=len)
    views = [v for v in group.values() if v.seen > 0.7 and v.lines >= 3]
    odd = tiles.replace(views[0], height=views[0].height * 0.8)      # sees tiles 25% too big
    kept = tiles._agreeing(room.rec, room.lay, [odd] + views[1:])
    assert len(views) > 3 and [v.frame for v in kept] == [v.frame for v in views[1:]]


def test_a_count_that_does_not_fit_the_tiles_in_the_photos_is_dropped(room, monkeypatch):
    room.count_tiles(TILE * 100)
    real = tiles.ends

    def short(rec, lay, v):                              # the left wall seen a whole tile too early
        return {s: (at + (s == "left"), n) for s, (at, n) in real(rec, lay, v).items()}

    assert 0 in tiles.count(room.rec, room.lay, TILE, room._rows[1])
    monkeypatch.setattr(tiles, "ends", short)
    assert 0 not in tiles.count(room.rec, room.lay, TILE, room._rows[1])


def test_a_silly_tile_size_is_refused(room):
    with pytest.raises(ToolError, match="tile_cm"):
        room.count_tiles(6)


def spot(room, frame, p):
    c2r, K = room_cameras(room.rec, room.lay)[frame], room.rec.K[frame]
    c = np.linalg.inv(c2r) @ np.append(p, 1)
    h, w = room.rec.depth[frame].shape
    k = room.rec.images[frame].shape[0] / h
    x, y = c[0] / c[2] * K[0, 0] + K[0, 2], c[1] / c[2] * K[1, 1] + K[1, 2]
    return (x * k, y * k) if c[2] > 0.2 and 1 < x < w - 1 and 1 < y < h - 1 else None


def on_one_wall(room):
    """A 50 cm strip on a wall, and that wall's foot and top, all in one photo."""
    k = room.lay.size[1] / H
    for i in range(8):
        for side, (axis, at) in room._planes().items():
            if side in ("floor", "ceiling"):
                continue
            for a in np.linspace(-1, 1, 9):
                p = [np.insert([a, y], 0, at) if axis == 0 else np.array([a, y, at])
                     for y in (1.0 * k, 1.5 * k, 0, H * k)]
                if axis == 0:
                    p = [np.array([at, q[2], a]) for q in p]
                xy = [spot(room, i, q) for q in p]
                if all(xy):
                    return i, xy
    return None


def test_a_known_object_sets_only_the_height(room, monkeypatch):
    room.found.references.clear()
    found = on_one_wall(room)
    if found is None:                    # no photo shows a whole wall: look through a wider lens
        K = room.rec.K.copy()
        K[:, 0, 0] = K[:, 1, 1] = 45
        monkeypatch.setattr(room.rec, "K", K)
        monkeypatch.setattr(room, "_point", lambda i, x, y: room._ray(i, x, y)[0] + room._ray(
            i, x, y)[1] * _to_wall(room, i, x, y))
        found = on_one_wall(room)
    i, (low, high, foot, top) = found
    out = room.wall_height_from_object("ruler", 50, i, *low, *high, *foot, *top)
    size = room.lay.size * room.stretch()
    assert out["accepted"] and size[1] == pytest.approx(H, rel=0.02)
    with pytest.raises(ToolError, match="too far"):
        room.wall_height_from_object("ruler", 90, i, *low, *high, *foot, *top)
    with pytest.raises(ToolError, match="above the other"):
        room.wall_height_from_object("ruler", 50, i, *low, *high, foot[0] + 900 if foot[0] < 1 else 1,
                                     foot[1], *top)


def _to_wall(room, i, x, y):
    o, ray, *_ = room._ray(i, x, y)
    return min(t for a, at in room._planes().values() if abs(ray[a]) > 1e-6
               and (t := (at - o[a]) / ray[a]) > 0)
