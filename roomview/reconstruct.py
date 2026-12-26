"""Video frames -> camera poses, depth maps and a first metric scale.

DA3-BASE looks at all frames together and returns consistent cameras and depth, but in
arbitrary units. DA3METRIC-LARGE looks at one frame at a time and returns depth in metres.
Comparing the two gives the scale. Both checkpoints are Apache 2.0 (the bigger "nested"
model does this in one go but is licensed for non-commercial use only).
"""
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from . import config
from .vendor.depth_anything_3.cfg import create_object, load_config

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class Reconstruction:
    images: list[np.ndarray]      # full-size RGB frames, used for texture
    depth: np.ndarray             # N,H,W in metres once `scale` has been applied
    conf: np.ndarray              # N,H,W
    K: np.ndarray                 # N,3,3 intrinsics at depth-map resolution
    c2w: np.ndarray               # N,4,4 OpenCV camera-to-world, metres
    scale_samples: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # ^ per-frame metric scale estimates divided by their median (spread = uncertainty)
    walk: "Reconstruction | None" = None    # the cameras as walked along the video, see refine


def _weights(name: str) -> Path:
    if config.MODEL_DIR:
        return Path(config.MODEL_DIR) / name / "model.safetensors"
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(f"depth-anything/{name}", "model.safetensors"))


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)  # one at a time: the metric model alone is 1.3 GB
def _load(name: str):
    cfg = Path(__file__).parent / "vendor/depth_anything_3/configs" / f"{name.lower()}.yaml"
    # Build the network without memory, then point it at the weights file. This halves peak
    # memory, and the file's pages can be dropped again when a laptop runs low.
    with torch.device("meta"):
        net = create_object(load_config(str(cfg))).eval()
    state = {k.removeprefix("model."): v for k, v in load_file(str(_weights(name))).items()}
    missing, _ = net.load_state_dict(state, strict=False, assign=True)
    # The published weights leave out side outputs the network never uses at inference.
    missing = [k for k in missing if "output_conv2_aux" not in k]
    if missing:
        raise RuntimeError(f"{name}: weights do not match the network ({missing[:3]} ...)")
    for m in net.modules():
        if any(p.is_meta for p in m.parameters(recurse=False)):
            m.to_empty(device="cpu", recurse=False)
            for p in m.parameters(recurse=False):
                torch.nn.init.zeros_(p)
    left = [k for k, b in net.named_buffers() if b.is_meta]
    if left:
        raise RuntimeError(f"{name}: buffers without values: {left[:3]}")
    return net.to(device())


def _prepare(img: np.ndarray, res: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = res / max(h, w)
    nh, nw = (max(14, round(x * s / 14) * 14) for x in (h, w))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def _run(name: str, small: list[np.ndarray]) -> dict:
    x = np.stack([(im.astype(np.float32) / 255 - MEAN) / STD for im in small])
    x = torch.from_numpy(x).permute(0, 3, 1, 2)[None].to(device())
    with torch.inference_mode():
        if device() == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.autocast("cuda", dtype=dtype):
                out = _load(name)(x)
        else:
            out = _load(name)(x)
    return {k: v[0].float().cpu().numpy() for k, v in out.items() if torch.is_tensor(v)}


def reconstruct(images: list[np.ndarray], progress=lambda msg, frac: None,
                follow=None, between=None) -> Reconstruction:
    small = [_prepare(im, config.PROCESS_RES) for im in images]
    progress("Working out where the camera was", 0.1)
    out = _run(config.POSE_MODEL, small)
    depth, conf, K = out["depth"], out["depth_conf"], out["intrinsics"]
    depth, conf = (a.reshape(len(images), *small[0].shape[:2]) for a in (depth, conf))
    w2c = np.tile(np.eye(4), (len(images), 1, 1))
    w2c[:, :3] = out["extrinsics"][:, :3]
    c2w = np.linalg.inv(w2c)

    pick = np.unique(np.linspace(0, len(images) - 1, config.METRIC_FRAMES).round().astype(int))
    ratios = []
    for n, i in enumerate(pick):
        progress("Working out real-world size", 0.4 + 0.3 * n / len(pick))
        raw = _run(config.METRIC_MODEL, [small[i]])["depth"].reshape(depth[i].shape)
        metres = raw * (K[i, 0, 0] + K[i, 1, 1]) / 2 / 300.0  # formula from the DA3 README
        good = conf[i] >= np.quantile(conf[i], 0.3)
        ratios.append(np.median(metres[good] / depth[i][good]))
    ratios = np.array(ratios)
    scale = float(np.median(ratios))
    c2w[:, :3, 3] *= scale
    rec = Reconstruction(images, depth * scale, conf, K, c2w, ratios / scale)

    from .refine import refine                           # it needs this module's classes
    rec, stretch, report = refine(rec, lambda m, f: progress(m, 0.7 + 0.3 * f), follow,
                                  between)
    print("frame alignment:", {k: round(v, 2) for k, v in report.items()}, flush=True)
    # Frames and zoom changed a little, so ask the same metric estimates again.
    zoom = (rec.K[pick, 0, 0] + rec.K[pick, 1, 1]) / (K[pick, 0, 0] + K[pick, 1, 1])
    ratios = rec.scale_samples * zoom * np.exp(-stretch[pick])
    k = float(np.median(ratios))
    c2w = rec.c2w.copy()
    c2w[:, :3, 3] *= k
    if rec.walk is not None:
        path = rec.walk.c2w.copy()
        path[:, :3, 3] *= k
        rec.walk = replace(rec.walk, depth=rec.walk.depth * k, c2w=path)
    return replace(rec, depth=rec.depth * k, c2w=c2w, scale_samples=ratios / k)
