"""Write the textured room as a standard .glb file (opens in any 3D viewer)."""
import json
import struct

import cv2
import numpy as np

from .mesh import RoomMesh


def write_glb(mesh: RoomMesh, scale: float, jpeg_quality: int = 82) -> bytes:
    blob, views, accessors = bytearray(), [], []

    def add(data: bytes, target=None) -> int:
        while len(blob) % 4:
            blob.append(0)
        view = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            view["target"] = target
        blob.extend(data)
        views.append(view)
        return len(views) - 1

    def accessor(arr, ctype, kind, target, **extra) -> int:
        accessors.append({"bufferView": add(arr.tobytes(), target), "componentType": ctype,
                          "count": len(arr), "type": kind, **extra})
        return len(accessors) - 1

    prims, materials, tex, images = [], [], [], []
    for i in np.unique(mesh.label[mesh.label >= 0]):
        m = mesh.label == i
        corner = mesh.faces[m].ravel()
        used, idx = np.unique(corner, return_inverse=True)   # one uv per vertex per frame
        uv = np.zeros((len(used), 2), np.float32)
        uv[idx.ravel()] = mesh.uv[m].reshape(-1, 2)
        extra = {}
        if mesh.shade is not None:                       # viewers multiply in linear light
            shade = np.ones((len(used), 3), np.float32)
            shade[idx.ravel()] = mesh.shade[m].reshape(-1, 3) ** 2.2
            extra["COLOR_0"] = accessor(shade, 5126, "VEC3", 34962)
        pos = (mesh.verts[used] * scale).astype(np.float32)
        ok, jpg = cv2.imencode(".jpg", mesh.textures[i][:, :, ::-1],
                               [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        images.append({"bufferView": add(jpg.tobytes()), "mimeType": "image/jpeg"})
        tex.append({"source": len(images) - 1, "sampler": 0})
        materials.append({"pbrMetallicRoughness": {
            "baseColorTexture": {"index": len(tex) - 1}, "metallicFactor": 0},
            "extensions": {"KHR_materials_unlit": {}}})
        prims.append({
            "attributes": {
                "POSITION": accessor(pos, 5126, "VEC3", 34962, min=pos.min(0).tolist(),
                                     max=pos.max(0).tolist()),
                "TEXCOORD_0": accessor(uv, 5126, "VEC2", 34962), **extra},
            "indices": accessor(idx.ravel().astype(np.uint32), 5125, "SCALAR", 34963),
            "material": len(materials) - 1})
    doc = {"asset": {"version": "2.0", "generator": "roomview"}, "scene": 0,
           "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "room"}],
           "meshes": [{"primitives": prims}], "materials": materials, "textures": tex,
           "images": images, "samplers": [{"wrapS": 33071, "wrapT": 33071, "minFilter": 9987,
                                           "magFilter": 9729}],
           "extensionsUsed": ["KHR_materials_unlit"], "accessors": accessors,
           "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    return (struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(blob))
            + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))
