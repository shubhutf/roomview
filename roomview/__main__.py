"""Command line.

    python -m roomview serve                     the web app
    python -m roomview run room.mp4 [--out dir]  one video, no web app
    python -m roomview tool <job> <name> [json]  call one agent tool by hand
    python -m roomview render <job>              rebuild the viewer for a job
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(prog="roomview", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p = sub.add_parser("run")
    p.add_argument("video")
    p.add_argument("--out", type=Path)
    p.add_argument("--no-agent", action="store_true")
    for side in ("width", "depth", "height"):
        p.add_argument(f"--{side}", type=float, help=f"tape-measured {side} in feet")
    p.add_argument("--whatsapp", help="owner's number, so the renter can ask about a spot")
    p = sub.add_parser("analyse")
    p.add_argument("video"); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("tool")
    p.add_argument("job", type=Path); p.add_argument("name"); p.add_argument("args", nargs="?",
                                                                             default="{}")
    p = sub.add_parser("render")
    p.add_argument("job", type=Path)
    a = ap.parse_args()

    if a.cmd == "serve":
        import uvicorn
        uvicorn.run("roomview.server:app", host=a.host, port=a.port)
        return
    from . import pipeline

    def say(msg, frac=None):
        print(f"[{'' if frac is None else f'{frac:.0%}':>4}] {msg}", flush=True)

    if a.cmd == "run":
        out = a.out or Path("data") / Path(a.video).stem
        known = {k: getattr(a, k) for k in ("width", "depth", "height") if getattr(a, k)}
        d = pipeline.process(a.video, out, known, not a.no_agent, say,
                             pipeline.phone(a.whatsapp))
        w, h, dep = d["size_ft"]
        print(f"\n{w:.1f} x {dep:.1f} ft, {h:.1f} ft high, within about {d['error_pct']}%")
        if d["run"]["agent_problem"]:
            print("Claude did not run:", d["run"]["agent_problem"])
        print("Open", out / "room.html")
    elif a.cmd == "analyse":
        room = pipeline.analyse(a.video, a.out, say)
        print(json.dumps(room.room_status(), indent=1))
    elif a.cmd == "render":
        d = pipeline.render(pipeline.load(a.job), a.job, say)
        print(d["size_ft"], d["seen_pct"])
    else:
        room = pipeline.load(a.job)
        if a.name not in ("contact_sheet", "view_frame", "room_status", "measure",
                          "add_reference", "remove_reference", "choose_surface", "mark",
                          "add_host_measurement", "finish"):
            ap.error("unknown tool")
        out = getattr(room, a.name)(**json.loads(a.args))
        if isinstance(out, np.ndarray):
            path = a.job / f"{a.name}.jpg"
            cv2.imwrite(str(path), out[:, :, ::-1])
            print(path)
        else:
            pipeline.save(room, a.job)
            print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
