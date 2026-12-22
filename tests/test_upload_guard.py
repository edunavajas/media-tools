"""The transcription upload is refused before the body is read."""
import asyncio

import pytest

from app import openai_api
from app.main import app
from tests.conftest import AUTH_HEADERS, TEST_TOKEN

PATH = "/v1/audio/transcriptions"


def call(headers: dict[str, str], chunks: list[bytes], path: str = PATH):
    """Drive the ASGI app directly to see how much of the body it pulls."""
    pulled = []
    sent = []
    queue = list(chunks)

    async def receive():
        body = queue.pop(0) if queue else b""
        pulled.append(len(body))
        return {"type": "http.request", "body": body, "more_body": bool(queue)}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(),
        "root_path": "", "query_string": b"", "client": ("test", 1), "server": ("test", 80),
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
    }
    asyncio.run(app(scope, receive, send))
    statuses = [m["status"] for m in sent if m["type"] == "http.response.start"]
    return statuses, len(pulled)


MULTIPART = {"content-type": "multipart/form-data; boundary=x"}
PART = b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.mp3"\r\n\r\n'


@pytest.fixture(autouse=True)
def token(monkeypatch):
    monkeypatch.setenv("MEDIA_TOOLS_TOKEN", TEST_TOKEN)


@pytest.mark.parametrize("auth", [{}, {"authorization": "Bearer wrong"}])
def test_a_bad_token_never_reads_the_body(auth):
    statuses, pulls = call({**MULTIPART, **auth}, [PART, b"x" * 100])
    assert statuses == [401]
    assert pulls == 0


def test_a_declared_oversize_body_is_not_read(monkeypatch):
    monkeypatch.setattr(openai_api, "MAX_BODY_BYTES", 1000)
    headers = {**MULTIPART, **AUTH_HEADERS, "content-length": "5000"}
    assert call(headers, [PART, b"x" * 100]) == ([413], 0)


def test_without_content_length_it_stops_at_the_limit(monkeypatch):
    monkeypatch.setattr(openai_api, "MAX_BODY_BYTES", 1000)
    statuses, pulls = call({**MULTIPART, **AUTH_HEADERS}, [PART] + [b"x" * 400] * 50)
    assert statuses == [413]
    assert pulls <= 4


def test_other_routes_are_untouched(monkeypatch):
    monkeypatch.setattr(openai_api, "MAX_BODY_BYTES", 1)
    statuses, _ = call({"content-type": "application/json", "content-length": "2"}, [b"{}"], "/download/probe")
    assert statuses == [401]
