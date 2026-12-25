"""Runs the real agent loop and the real Anthropic SDK against a local stand-in for the API.

This proves the wiring (tools, images, results, scale updates). It does not prove how well
Claude reads a room; that needs a real key.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import anthropic
import pytest

from roomview.agent import inspector, run_agent
from roomview.config import M_TO_FT
from roomview.layout import find_layout
from roomview.tools import RoomTools
from tests.synthetic import DEPTH, HEIGHT, WIDTH, make_room
from tests.test_measure import frame_seeing


@pytest.fixture
def fake_api():
    seen, script = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            calls = script[len(seen) - 1]
            content = [{"type": "tool_use", "id": f"toolu_{len(seen)}_{k}", "name": n, "input": a}
                       for k, (n, a) in enumerate(calls)] or [{"type": "text", "text": "Done."}]
            body = json.dumps({
                "id": f"msg_{len(seen)}", "type": "message", "role": "assistant",
                "model": "claude-opus-5-6", "content": content, "stop_sequence": None,
                "stop_reason": "tool_use" if calls else "end_turn",
                "usage": {"input_tokens": 100, "output_tokens": 20,
                          "cache_read_input_tokens": 50, "cache_creation_input_tokens": 0},
            }).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    client = anthropic.Anthropic(api_key="test-only", max_retries=0,
                                 base_url=f"http://127.0.0.1:{srv.server_port}")
    yield client, seen, script
    srv.shutdown()


def results(request):
    last = request["messages"][-1]["content"]
    return [b for b in last if b["type"] == "tool_result"]


def test_agent_corrects_scale_and_writes_up(fake_api):
    client, seen, script = fake_api
    rec = make_room(network_scale=0.9)
    room = RoomTools(rec, find_layout(rec))
    a, b = (WIDTH / 2, 0.5, -1.0), (WIDTH / 2, 0.5, 0.2)
    i, px = frame_seeing(room, a, b)
    pts = dict(zip(("x1", "y1", "x2", "y2"), (*px[0][:2], *px[1][:2])))
    script += [
        [("room_status", {}), ("view_frame", {"frame": i})],
        [("add_reference", {"object": "2 floor tiles", "known_ft": 1.2 * M_TO_FT, "frame": i,
                            "confidence": "high", **pts})],
        [("measure", {"frame": 999, **pts})],
        [("finish", {"room_type": "Bedroom", "summary": "A plain room.",
                     "visit_checks": ["Measure one wall"]})],
        [],
    ]
    said = []
    usage = run_agent(room, said.append, client)

    s, _ = room.scale()
    assert room.lay.size * s == pytest.approx([WIDTH, HEIGHT, DEPTH], rel=0.05)
    assert room.found.room_type == "Bedroom"
    assert usage["turns"] == 5
    assert "Using as a ruler: 2 floor tiles" in said

    first = seen[0]
    assert first["model"] == "claude-opus-5-6"
    assert any(b["type"] == "image" for b in first["messages"][0]["content"])
    assert {t["name"] for t in first["tools"]} >= {"add_reference", "choose_surface", "mark"}
    # Both parallel calls come back in one message, and the frame comes back as a picture.
    assert len(results(seen[1])) == 2
    assert any(c["type"] == "image" for c in results(seen[1])[1]["content"])
    # A bad call returns a message Claude can act on instead of crashing the run.
    assert "frame must be" in json.dumps(results(seen[3])[0]["content"])


def test_claude_is_told_about_the_known_object(fake_api):
    client, seen, script = fake_api
    rec = make_room()
    room = RoomTools(rec, find_layout(rec))
    room.known_object = {"name": "Blue book", "height": 25.0, "width": 18.7}
    script += [[("wall_height_from_object", {
        "object": "Blue book", "known_cm": 25, "frame": 999, "x1": 1, "y1": 1, "x2": 1, "y2": 90,
        "foot_x": 1, "foot_y": 200, "top_x": 1, "top_y": 0})], []]
    run_agent(room, client=client)
    said = json.dumps(seen[0]["messages"][0]["content"])
    assert "Blue book" in said and "25 cm high and 18.7 cm wide" in said
    assert "frame must be" in json.dumps(results(seen[1])[0]["content"])


def test_claude_checks_the_finished_room(fake_api):
    client, seen, script = fake_api
    rec = make_room()
    room = RoomTools(rec, find_layout(rec))
    script += [[("view_frame", {"frame": 2})],
               [("leave_out", {"frame": 3}), ("keep_fan", {"frame": 0})], []]
    usage = {}
    inspector(client=client, usage=usage)([rec.images[0]] * 3, ["Round 1: worse, so undone."], room)

    assert room.repairs.drop == [3] and usage["turns"] == 3
    first = seen[0]["messages"][0]["content"]
    assert sum(b["type"] == "image" for b in first) == 3
    assert "worse, so undone" in first[0]["text"]
    assert {t["name"] for t in seen[0]["tools"]} == {"view_frame", "keep_fan", "square_up",
                                                     "leave_out", "paint_from"}
    assert "no whole ceiling fan" in json.dumps(results(seen[2])[1]["content"])
