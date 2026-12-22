"""Recordings on the Raspberry Pi rig, fetched over the local network.

The browser can't read the Pi's page directly (another origin), so the engine
fetches for it. Read-only: the list of recordings, and the two files of each.

The person may type the Pi's address, and the engine then connects to it. To
keep that from reaching anything else, only a private IPv4 address is accepted,
the port and the paths are fixed, and redirects are not followed.
"""

import ipaddress
import re
from typing import Literal

import httpx
from fastapi import APIRouter, Header
from fastapi.responses import StreamingResponse

from app.core.config import settings
from app.core.errors import APIError

router = APIRouter(prefix="/pi")

PORT = 8080
FILES = {"video.mp4": "video/mp4", "sensor_log.json": "application/json"}
_NAME = re.compile(r"[A-Za-z0-9_-]{1,80}")
_PASSED_ON = ("content-length", "content-range", "accept-ranges", "etag")
_LAN = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]


def _base_url(host: str | None) -> str:
    text = (host or "").strip() or settings.pi_address
    try:
        address = ipaddress.IPv4Address(text)
    except ValueError:
        address = None
    if address is None or not any(address in network for network in _LAN):
        raise APIError(422, "invalid_pi_address", "Enter the Pi's address on your Wi-Fi, for example 192.168.0.109.")
    return f"http://{address}:{PORT}"


def _client() -> httpx.Client:
    return httpx.Client(timeout=httpx.Timeout(20.0, connect=4.0), trust_env=False, follow_redirects=False)


def _unreachable(base: str) -> APIError:
    return APIError(
        502,
        "pi_unreachable",
        f"The Raspberry Pi didn't answer at {base.removeprefix('http://')}. Check that it is switched on and on the same "
        "Wi-Fi as the computer running this website. It needs about a minute to start.",
    )


@router.get("/recordings")
def list_recordings(host: str | None = None) -> dict:
    base = _base_url(host)
    try:
        with _client() as client:
            response = client.get(f"{base}/recordings.json")
    except httpx.HTTPError as exc:
        raise _unreachable(base) from exc
    try:
        found = response.json()["recordings"] if response.status_code == 200 else None
    except (ValueError, KeyError, TypeError):
        found = None
    if not isinstance(found, list):
        raise APIError(502, "not_a_rig", "Something answered at that address, but it isn't the VigilNetra rig or its software is too old.")
    return {"address": base.removeprefix("http://").removesuffix(f":{PORT}"), "recordings": found}


@router.get("/recordings/{name}/{kind}")
def get_recording_file(
    name: str,
    kind: Literal["video.mp4", "sensor_log.json"],
    host: str | None = None,
    download: bool = False,
    range_header: str | None = Header(None, alias="Range"),
) -> StreamingResponse:
    if not _NAME.fullmatch(name):
        raise APIError(404, "recording_not_found", "This recording isn't on the Pi.")
    base = _base_url(host)
    client = _client()
    try:
        request = client.build_request(
            "GET", f"{base}/r/{name}/{kind}", headers={"Range": range_header} if range_header else None
        )
        response = client.send(request, stream=True)
    except httpx.HTTPError as exc:
        client.close()
        raise _unreachable(base) from exc
    if response.status_code not in (200, 206, 416):
        response.close()
        client.close()
        raise APIError(404, "recording_not_found", "This recording isn't on the Pi any more.")

    def body():
        try:
            yield from response.iter_raw()
        finally:
            response.close()
            client.close()

    headers = {k: response.headers[k] for k in _PASSED_ON if k in response.headers}
    headers["X-Content-Type-Options"] = "nosniff"
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{name}_{kind}"'
    return StreamingResponse(body(), status_code=response.status_code, media_type=FILES[kind], headers=headers)
