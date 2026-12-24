"""The agent: Claude looks at the room, works out what can be used as a ruler, and measures it.

Needs ANTHROPIC_API_KEY (or an `ant auth login` session). Without either, the pipeline still
runs on the depth network's own scale and says so in the result.
"""
import base64
import json

import anthropic
import cv2
import numpy as np
from anthropic import beta_tool

from . import config
from .tools import RoomTools, ToolError

SYSTEM = """\
You check a 3D reconstruction of a rented room in India, made from a phone video. A renter in \
another city will judge the room only from your result, so wrong sizes cost them a wasted trip.

The geometry is already reconstructed and its proportions are usually right within 1 to 3%, but \
its overall scale is not: on test rooms it came out between 15% too small and 10% too big. So most \
references should imply a scale factor between 0.9 and 1.2. One outside that is more likely a \
wrong assumption about the object than a true correction. A wall may also be placed wrongly. Your job, in this order:

1. Surfaces. Compare room_status with the frames. The default is the outermost large plane on \
each side. Override it with choose_surface when the frames show it is wrong: a mirror or glass \
creates a false room behind the real wall, a view through a doorway shows the next room, a \
full-height wardrobe can hide a wall. Do this before anything else.
2. Scale. Find things whose real size you know, and register 4 to 8 measurements with \
add_reference, from at least 4 different frames. Each frame is off by about 6% on its own, so \
measure the same floor tiles again in every frame that shows them, in both directions, and register \
all of them, not only the ones that agree. \
Open the frame with view_frame first and place points precisely on the edges. Good references: \
floor tiles (the best; count several in a row; "2 ft" tiles are 600 mm = 1.97 ft, others 1 ft or \
2x4 ft), door height (anything from 6'3" to 7'6", so "low" confidence) or main and bedroom door width (3 ft to 3'3"; bathrooms 2'6"), \
standard mattress length (6'3" or 6'6"), single bed width (3 ft), kitchen counter height \
(2'9"), A4 paper, a light switch plate, a 1.5 ton split AC indoor unit (about 3'3" wide). \
Prefer long, flat things on a wall or the floor, seen face-on from 6 to 10 ft away. Use different \
frames, different surfaces and different kinds of objects, so one wrong assumption cannot shift \
everything: doors in particular are not always standard. Say "high" confidence only when the size \
is truly standard. If references disagree, look again and remove the wrong one.
3. Contents. mark every door, window and opening, and the main furniture (up to 8 items).
4. finish with the room type, a summary and what to check on the visit.

Never state a measurement you did not get from a tool. Write the summary for the renter: 2 or 3 \
short plain sentences on what the room is like, how it is lit and what fits, using only what is \
visible. visit_checks: 3 to 5 short, specific things to confirm in person, starting with one \
measurement they can check with a phone or tape, then anything the video did not show."""


def _image(rgb: np.ndarray) -> dict:
    ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.b64encode(buf).decode()}}


def build_tools(room: RoomTools, say=lambda msg: None) -> list:
    def run(message, fn, *args):
        say(message)
        try:
            return json.dumps(fn(*args))
        except ToolError as e:
            return json.dumps({"error": str(e)})

    @beta_tool
    def room_status() -> str:
        """Current room size, wall candidates per side, and scale references so far."""
        return run("Checking the walls", room.room_status)

    @beta_tool
    def view_frame(frame: int) -> list:
        """See one video frame at full size. Point coordinates for the other tools are pixels
        in this image, origin at the top left.

        Args:
            frame: Frame number from the contact sheet.
        """
        say(f"Looking closely at frame {frame}")
        try:
            im = room.view_frame(frame)
        except ToolError as e:
            return [{"type": "text", "text": str(e)}]
        return [{"type": "text", "text": f"Frame {frame}, {im.shape[1]}x{im.shape[0]} pixels"},
                _image(im)]

    @beta_tool
    def measure(frame: int, x1: float, y1: float, x2: float, y2: float) -> str:
        """Real distance between two points in a frame, using the current scale.

        Args:
            frame: Frame number.
            x1: First point, x pixel.
            y1: First point, y pixel.
            x2: Second point, x pixel.
            y2: Second point, y pixel.
        """
        return run("Measuring", room.measure, frame, x1, y1, x2, y2)

    @beta_tool
    def add_reference(object: str, known_ft: float, frame: int, x1: float, y1: float, x2: float,
                      y2: float, confidence: str) -> str:
        """Register something of known real size to correct the scale.

        Args:
            object: What it is and which dimension, e.g. "4 floor tiles in a row".
            known_ft: Its true length between the two points, in feet.
            frame: Frame number.
            x1: First end, x pixel.
            y1: First end, y pixel.
            x2: Other end, x pixel.
            y2: Other end, y pixel.
            confidence: "high", "medium" or "low": how sure you are of the true length.
        """
        return run(f"Using as a ruler: {object}", room.add_reference, object, known_ft, frame,
                   x1, y1, x2, y2, confidence)

    @beta_tool
    def remove_reference(object: str) -> str:
        """Remove a scale reference that turned out to be wrong.

        Args:
            object: The exact name used in add_reference.
        """
        return run(f"Dropping a doubtful ruler: {object}", room.remove_reference, object)

    @beta_tool
    def choose_surface(side: str, candidate: int, reason: str) -> str:
        """Use a different detected plane for a wall, the floor or the ceiling.

        Args:
            side: left, right, far, door, floor or ceiling (as seen when entering).
            candidate: Candidate id from room_status.
            reason: What in the frames shows this is the right plane.
        """
        return run(f"Correcting the {side} wall", room.choose_surface, side, candidate, reason)

    @beta_tool
    def mark(kind: str, label: str, frame: int, x1: float, y1: float, x2: float, y2: float) -> str:
        """Place an item in the 3D room from a box around it in a frame, and get its size.

        Args:
            kind: "object", "door", "window" or "opening".
            label: Short name shown to the renter, e.g. "Bed" or "Window". Must be unique.
            frame: Frame where the whole item is visible. If none shows all of it, mark it once
                in each of two frames with the same label; the boxes are joined.
            x1: Left edge.
            y1: Top edge.
            x2: Right edge.
            y2: Bottom edge.
        """
        return run(f"Placing: {label}", room.mark, kind, label, frame, x1, y1, x2, y2)

    @beta_tool
    def finish(room_type: str, summary: str, visit_checks: list[str]) -> str:
        """Save the result. Call once, at the end.

        Args:
            room_type: e.g. "Bedroom" or "Living room".
            summary: 2 or 3 short plain sentences for the renter.
            visit_checks: 3 to 5 short things to confirm on the visit.
        """
        return run("Writing it up", room.finish, room_type, summary, visit_checks)

    return [room_status, view_frame, measure, add_reference, remove_reference, choose_surface,
            mark, finish]


def available() -> bool:
    try:
        c = anthropic.Anthropic()
    except Exception:
        return False
    return bool(c.api_key or c.auth_token or getattr(c, "credentials", None))


def run_agent(room: RoomTools, say=lambda msg: None, client=None) -> dict:
    client = client or anthropic.Anthropic()
    first = [
        {"type": "text", "text": "All frames of the video in order, numbered. Frame 0 is at the "
                                 "door."},
        _image(room.contact_sheet()),
        {"type": "text", "text": "Current state:\n" + json.dumps(room.room_status())},
    ]
    runner = client.beta.messages.tool_runner(
        model=config.CLAUDE_MODEL,
        max_tokens=16000,
        max_iterations=40,
        thinking={"type": "adaptive"},
        output_config={"effort": "medium"},
        cache_control={"type": "ephemeral"},
        betas=["server-side-fallback-2026-07-01"],
        extra_body={"fallbacks": "default"},   # retry on another model if one declines
        system=SYSTEM,
        tools=build_tools(room, say),
        messages=[{"role": "user", "content": first}],
    )
    usage = {"input": 0, "cached": 0, "output": 0, "turns": 0}
    last = None
    for last in runner:
        u = last.usage
        usage["input"] += u.input_tokens + (u.cache_creation_input_tokens or 0)
        usage["cached"] += u.cache_read_input_tokens or 0
        usage["output"] += u.output_tokens
        usage["turns"] += 1
    if last is not None and last.stop_reason == "refusal":
        raise RuntimeError("Claude declined to look at this video")
    room.found.agent = config.CLAUDE_MODEL
    return usage
