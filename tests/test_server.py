import time

import pytest
from fastapi.testclient import TestClient

from roomview import config, pipeline, server


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    return TestClient(server.app)


def wait(client, job):
    for _ in range(100):
        s = client.get(f"/api/rooms/{job}").json()
        if s["state"] in ("done", "failed"):
            return s
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_home_page(client):
    assert "Upload one video" in client.get("/").text


def test_a_file_that_is_not_a_video_gets_a_clear_message(client, tmp_path):
    job = client.post("/api/rooms", files={"video": ("notes.mp4", b"hello")}).json()["id"]
    s = wait(client, job)
    assert s["state"] == "failed"
    assert "video" in s["error"].lower()
    assert not list((tmp_path / job).glob("video*"))      # the upload is not kept


def test_upload_view_and_download(client, tmp_path, monkeypatch):
    seen = {}

    def fake(video, folder, known, use_agent, say, contact, tile_cm, known_object):
        seen.update(known, contact=contact, tile=tile_cm, thing=known_object)
        (folder / "room.html").write_text("<p>room</p>")
        return {"size_ft": [10, 8, 12], "error_pct": 4, "run": {"agent_problem": None}}

    monkeypatch.setattr(pipeline, "process", fake)
    job = client.post("/api/rooms", files={"video": ("a.mov", b"x")},
                      data={"depth": "12.5", "whatsapp": "098765 43210", "tile": "60.5",
                            "thing": " Blue  book", "thing_height": "25"}).json()["id"]
    assert wait(client, job)["size_ft"] == [10, 8, 12]
    assert seen == {"depth": 12.5, "contact": "919876543210", "tile": 60.5,
                    "thing": {"name": "Blue book", "height": 25}}
    assert client.get(f"/r/{job}").text == "<p>room</p>"
    assert "attachment" in client.get(f"/r/{job}?download=true").headers["content-disposition"]


def test_bad_requests(client):
    r = client.post("/api/rooms", files={"video": ("a.mp4", b"x")}, data={"width": "400"})
    assert r.status_code == 400
    r = client.post("/api/rooms", files={"video": ("a.mp4", b"x")}, data={"whatsapp": "call me"})
    assert r.status_code == 400 and "country code" in r.json()["detail"]
    for data in ({"tile": "6"}, {"thing": "Book"}, {"thing_height": "25"},
                 {"thing": "Book", "thing_width": "900"}):
        assert client.post("/api/rooms", files={"video": ("a.mp4", b"x")},
                           data=data).status_code == 400
    assert client.get("/r/..%2f..%2fsecret").status_code == 404
    assert client.get("/r/doesnotexist").status_code == 404


@pytest.mark.parametrize("typed, sent", [
    ("", ""), (None, ""), ("9876543210", "919876543210"), ("09876543210", "919876543210"),
    ("+91 98765-43210", "919876543210"), ("0091 98765 43210", "919876543210"),
    ("919876543210", "919876543210"), ("+1 (415) 555-0100", "14155550100")])
def test_whatsapp_numbers(typed, sent):
    assert pipeline.phone(typed) == sent


@pytest.mark.parametrize("typed", ["12345", "call me", "98765x43210", "+91 98765 43210 98765"])
def test_wrong_whatsapp_numbers_are_refused(typed):
    with pytest.raises(ValueError, match="country code"):
        pipeline.phone(typed)
