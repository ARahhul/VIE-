"""The Raspberry Pi proxy, against a stand-in for the rig's web page."""

import httpx
import pytest
from fastapi.testclient import TestClient

import app.api.pi as pi
from app.main import app

LISTING = {"recordings": [{"name": "20261222_100337_test", "ready": True}]}


@pytest.fixture()
def rig(monkeypatch):
    seen = []

    def answer(request):
        seen.append(request)
        if request.url.path == "/recordings.json":
            return httpx.Response(200, json=LISTING)
        if request.url.path == "/r/20261222_100337_test/video.mp4":
            if request.headers.get("range") == "bytes=0-3":
                return httpx.Response(206, content=iter([b"0123"]), headers={"Content-Range": "bytes 0-3/10"})
            return httpx.Response(200, content=iter([b"0123456789"]))
        return httpx.Response(404)

    monkeypatch.setattr(pi, "_client", lambda: httpx.Client(transport=httpx.MockTransport(answer)))
    return seen


def test_lists_and_streams(rig):
    client = TestClient(app)
    listing = client.get("/pi/recordings", params={"host": "192.168.1.20"}).json()
    assert listing == {"address": "192.168.1.20", **LISTING}
    assert str(rig[0].url) == "http://192.168.1.20:8080/recordings.json"

    url = "/pi/recordings/20261222_100337_test/video.mp4"
    assert client.get(url).content == b"0123456789"
    part = client.get(url, headers={"Range": "bytes=0-3"})
    assert (part.status_code, part.content, part.headers["content-range"]) == (206, b"0123", "bytes 0-3/10")
    assert "attachment" in client.get(url, params={"download": True}).headers["content-disposition"]
    assert client.get("/pi/recordings/gone/video.mp4").status_code == 404
    assert client.get("/pi/recordings/20261222_100337_test/passwd").status_code == 422


@pytest.mark.parametrize("host", ["127.0.0.1", "8.8.8.8", "169.254.169.254", "0.0.0.0", "localhost", "192.168.0.1:22", "192.168.0.1/x", "::1"])
def test_only_addresses_on_the_home_network(rig, host):
    response = TestClient(app).get("/pi/recordings", params={"host": host})
    assert response.status_code == 422 and response.json()["code"] == "invalid_pi_address"
    assert rig == []


def test_a_pi_that_is_off_is_explained(monkeypatch):
    def refuse(request):
        raise httpx.ConnectTimeout("no answer")

    monkeypatch.setattr(pi, "_client", lambda: httpx.Client(transport=httpx.MockTransport(refuse)))
    response = TestClient(app).get("/pi/recordings")
    assert response.status_code == 502 and "switched on" in response.json()["detail"]
