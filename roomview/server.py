"""Small web app: upload a video, watch progress, open or share the room."""
import queue
import re
import secrets
import shutil
import threading
import traceback
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from . import agent, config, pipeline

app = FastAPI(title="Room view")
JOBS: dict[str, dict] = {}
QUEUE: queue.Queue = queue.Queue()
MAX_BYTES = 600 * 1024 * 1024


def _folder(job_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,24}", job_id):
        raise HTTPException(404)
    return config.DATA_DIR / job_id


def _worker() -> None:
    """One room at a time: the models use all cores and a few GB of memory."""
    while True:
        job_id, video, known, contact, rulers = QUEUE.get()
        job = JOBS[job_id]
        job["state"] = "working"

        def say(msg, frac=None):
            if frac is not None:
                job["progress"] = max(job["progress"], round(frac, 3))
            if not job["steps"] or job["steps"][-1] != msg:
                job["steps"].append(msg)
        try:
            data = pipeline.process(video, _folder(job_id), known, True, say, contact,
                                    **rulers)
            job.update(state="done", size_ft=data["size_ft"], error_pct=data["error_pct"],
                       agent_problem=data["run"]["agent_problem"])
        except ValueError as e:                       # messages written for people
            job.update(state="failed", error=str(e))
        except Exception:
            traceback.print_exc()
            job.update(state="failed", error="Something went wrong while building the room. "
                                             "The server log has the details.")
        finally:
            # Do not keep people's home videos, or the frames saved for debugging.
            Path(video).unlink(missing_ok=True)
            (_folder(job_id) / "session.pkl").unlink(missing_ok=True)


threading.Thread(target=_worker, daemon=True).start()


@app.get("/")
def home():
    return FileResponse(pipeline.WEB / "index.html")


@app.get("/api/status")
def status():
    return {"agent_ready": agent.available()}


@app.post("/api/rooms")
def create(video: UploadFile = File(...), width: float | None = Form(None),
           depth: float | None = Form(None), height: float | None = Form(None),
           whatsapp: str | None = Form(None), tile: float | None = Form(None),
           thing: str | None = Form(None), thing_height: float | None = Form(None),
           thing_width: float | None = Form(None)):
    known = {k: v for k, v in (("width", width), ("depth", depth), ("height", height)) if v}
    if any(not 3 <= v <= 60 for v in known.values()):
        raise HTTPException(400, "Measurements should be between 3 and 60 feet.")
    if tile and not 20 <= tile <= 130:
        raise HTTPException(400, "A floor tile should be between 20 and 130 cm.")
    sides = {k: v for k, v in (("height", thing_height), ("width", thing_width)) if v}
    if any(not 5 <= v <= 250 for v in sides.values()):
        raise HTTPException(400, "The object should be between 5 and 250 cm.")
    thing = " ".join((thing or "").split())[:60]
    if bool(thing) != bool(sides):
        raise HTTPException(400, "Give the object's name and its height or width.")
    rulers = {"tile_cm": tile or None, "known_object": {"name": thing, **sides} if thing else None}
    try:
        contact = pipeline.phone(whatsapp)
    except ValueError as e:
        raise HTTPException(400, str(e))
    job_id = secrets.token_urlsafe(9)
    folder = _folder(job_id)
    folder.mkdir(parents=True)
    path = folder / ("video" + (Path(video.filename or "").suffix.lower()[:5] or ".mp4"))
    size = 0
    with path.open("wb") as f:
        while chunk := video.file.read(1 << 20):
            size += len(chunk)
            if size > MAX_BYTES:
                break
            f.write(chunk)
    if size > MAX_BYTES:
        shutil.rmtree(folder)
        raise HTTPException(413, "This video is over 600 MB. Film a shorter one, about a minute.")
    JOBS[job_id] = {"state": "waiting", "progress": 0.0, "steps": []}
    QUEUE.put((job_id, str(path), known, contact, rulers))
    return {"id": job_id}


@app.get("/api/rooms/{job_id}")
def room_state(job_id: str):
    if job_id in JOBS:
        return JOBS[job_id]
    if (_folder(job_id) / "room.html").exists():      # finished before a restart
        return {"state": "done", "progress": 1, "steps": []}
    raise HTTPException(404, "Room not found")


@app.get("/r/{job_id}")
def view(job_id: str, download: bool = False):
    path = _folder(job_id) / "room.html"
    if not path.exists():
        raise HTTPException(404, "Room not found")
    return FileResponse(path, media_type="text/html",
                        filename="room.html" if download else None)
