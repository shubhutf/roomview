"""A made-up room with exactly known geometry, seen by virtual cameras.

Lets the tests check the measuring code on its own, without downloading any model.
"""
import cv2
import numpy as np

from roomview.reconstruct import Reconstruction

WIDTH, HEIGHT, DEPTH = 3.4, 2.7, 4.6            # metres
BED = (np.array([-1.7, 0.0, -2.3]), np.array([-0.2, 0.5, -0.3]))   # against left + far walls


def _look(pos, yaw, pitch):
    """OpenCV camera-to-world (x right, y down, z forward); yaw 0 looks along -z."""
    f = np.array([-np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)])
    right = np.cross(f, [0, 1.0, 0])
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    T = np.eye(4)
    T[:3, :3] = np.stack([right, down, f], 1)
    T[:3, 3] = pos
    return T


def _hit(o, d):
    lo, hi = np.array([-WIDTH / 2, 0, -DEPTH / 2]), np.array([WIDTH / 2, HEIGHT, DEPTH / 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d > 0, (hi - o) / d, (lo - o) / d)
        room = np.nanmin(np.where(np.abs(d) < 1e-9, np.inf, t), -1)
        a, b = (BED[0] - o) / d, (BED[1] - o) / d
    near, far = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
    bed = np.where((near < far) & (near > 0), near, np.inf)
    return np.minimum(room, bed), bed < room


def make_room(network_scale=1.0, noise=0.0, tilt=0.0, n=14, seed=0) -> Reconstruction:
    """`network_scale` 0.9 means the depth network thinks everything is 10% too small."""
    rng = np.random.default_rng(seed)
    h, w, focal = 140, 210, 150.0
    K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]])
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rays = np.stack([(u - w / 2) / focal, (v - h / 2) / focal, np.ones_like(u)], -1)
    depth, poses, images = [], [], []
    for i in range(n):
        s = i / (n - 1)
        T = _look([0.5 + 0.5 * np.sin(6 * s), 1.5, 2.0 - 2.4 * np.sin(np.pi * s)],
                  0.1 + 2 * np.pi * s, 0.45 * np.sin(5 * np.pi * s))
        d = rays @ T[:3, :3].T
        t, bed = _hit(T[:3, 3], d)
        img = np.full((h, w, 3), 200, np.uint8)
        img[bed] = (90, 110, 160)
        images.append(np.repeat(np.repeat(img, 4, 0), 4, 1))
        # Networks are wrong in smooth patches, plus a little per-pixel grain.
        patch = cv2.resize(rng.standard_normal((5, 7)), (w, h), interpolation=cv2.INTER_CUBIC)
        depth.append(t * (1 + noise * patch + 0.3 * noise * rng.standard_normal(t.shape)))
        poses.append(T)
    poses, depth = np.array(poses), np.array(depth)
    # The network's world is arbitrary: turned, tilted and scaled.
    a, b = 0.7, tilt
    turn = (np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
            @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]))
    G = np.eye(4)
    G[:3, :3] = turn
    poses = G @ poses
    poses[:, :3, 3] = poses[:, :3, 3] * network_scale + [3, -1, 2]
    return Reconstruction(images, depth * network_scale, np.ones_like(depth), np.tile(K, (n, 1, 1)),
                          poses, 1 + 0.03 * rng.standard_normal(6))
