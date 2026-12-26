"""What each provider receives from an upload, and what it costs to get it there.

The real httpx and Groq SDK build the requests; only their socket layer is faked.
"""
import mimetypes
import os
import re
import ssl
import subprocess
import tempfile
from pathlib import Path

import httpx
import pytest

from app import config, openai_api, whisper_pipeline
from tests.conftest import AUTH_HEADERS

ANSWER = {"text": "hola", "segments": [], "language": "es", "duration": 1.0}
IN_MEMORY = 1000
ON_DISK = openai_api.MEMORY_UPLOAD_BYTES + 12345


@pytest.fixture()
def providers(monkeypatch):
    """Requests received, as (provider, filename, mime, audio, biggest chunk)."""
    monkeypatch.setenv("TRANSCRIPTION_PROVIDER", "nan")
    monkeypatch.setenv("GROQ_API_KEY", "unit-test-key")
    received = []
    statuses = {"nan": 200, "groq": 200}

    def handle(self, request):
        name = "nan" if request.url.host == "nan.test" else "groq"
        chunks = list(request.stream)
        body = b"".join(chunks)
        assert len(body) == int(request.headers["content-length"])
        boundary = request.headers["content-type"].split("boundary=")[1].encode()
        part = next(p for p in body.split(b"--" + boundary) if b'name="file"' in p)
        head, _, audio = part.partition(b"\r\n\r\n")
        filename = re.search(rb'filename="([^"]*)"', head)[1].decode()
        mime = re.search(rb"Content-Type: (\S+)", head)[1].decode()
        received.append((name, filename, mime, audio.removesuffix(b"\r\n"), max(map(len, chunks))))
        return httpx.Response(statuses[name], json=ANSWER, request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    received_and_statuses = type("Providers", (), {"received": received, "statuses": statuses})
    return received_and_statuses


def upload(client, audio: bytes, filename: str = "a.mp3"):
    return client.post(
        openai_api.UPLOAD_PATH, headers=AUTH_HEADERS,
        files={"file": (filename, audio, "application/octet-stream")},
    )


def forbid(monkeypatch, owner, name):
    def fail(*args, **kwargs):
        raise AssertionError(f"{name} must not be called")

    monkeypatch.setattr(owner, name, fail)


@pytest.mark.parametrize("size", [0, IN_MEMORY, openai_api.MEMORY_UPLOAD_BYTES, ON_DISK])
@pytest.mark.parametrize("first,second", [("nan", "groq"), ("groq", "nan")])
def test_both_providers_get_the_whole_audio_without_a_second_copy(
    client, providers, monkeypatch, size, first, second
):
    monkeypatch.setenv("TRANSCRIPTION_PROVIDER", first)
    providers.statuses[first] = 503
    forbid(monkeypatch, openai_api.shutil, "copyfileobj")
    forbid(monkeypatch, whisper_pipeline.subprocess, "run")
    audio = os.urandom(size)

    assert upload(client, audio).json() == {"text": "hola"}

    assert [r[0] for r in providers.received] == [first, second]
    for _, filename, mime, sent, biggest_chunk in providers.received:
        assert (filename, mime) == ("audio.mp3", "audio/mpeg")
        assert sent == audio
        assert biggest_chunk <= 64 * 1024  # streamed, never read whole
    assert not list(config.data_dir().glob("openai-*"))


def test_a_small_upload_never_reaches_the_disk(client, providers, monkeypatch):
    providers.statuses["nan"] = 503
    forbid(monkeypatch, tempfile.SpooledTemporaryFile, "rollover")
    assert upload(client, b"x" * IN_MEMORY).status_code == 200
    assert len(providers.received) == 2


@pytest.mark.parametrize("size", [IN_MEMORY, ON_DISK])
@pytest.mark.parametrize("sent,expected", [
    ("voz de Edu.wav", "audio.wav"),
    ("../../etc/nota.m4a", "audio.m4a"),
    ("sin-extension", "audio.mp3"),
    ("raro.m p3", "audio.mp3"),
    ("larga.abcdefghijk", "audio.abcdefg"),
])
def test_the_name_stays_private_and_keeps_a_safe_extension(client, providers, size, sent, expected):
    providers.statuses["nan"] = 503
    assert upload(client, b"x" * size, sent).status_code == 200
    guessed = mimetypes.guess_type(expected)[0] or "application/octet-stream"
    assert [r[:3] for r in providers.received] == [
        ("nan", expected, "audio/mpeg"), ("groq", expected, guessed),
    ]


@pytest.fixture()
def ffmpeg(monkeypatch):
    """Uploads over 100 bytes are re-encoded by a fake ffmpeg that can fail."""
    monkeypatch.setattr(whisper_pipeline, "AUDIO_API_SIZE_THRESHOLD", 100)
    state = type("Ffmpeg", (), {"inputs": [], "outputs": [], "broken": False})

    def run(command, **kwargs):
        source = Path(command[command.index("-i") + 1])
        state.inputs.append((source.name, source.read_bytes()))
        state.outputs.append(Path(command[-1]))
        if state.broken:
            raise subprocess.CalledProcessError(1, command)
        state.outputs[-1].write_bytes(b"re-encoded")

    monkeypatch.setattr(whisper_pipeline.subprocess, "run", run)
    return state


def test_a_provider_outage_does_not_encode_a_big_file_again(client, providers, ffmpeg):
    providers.statuses["nan"] = 503
    audio = os.urandom(101)
    assert upload(client, audio, "grande.wav").status_code == 200
    assert ffmpeg.inputs == [("audio.wav", audio)]
    assert [(r[0], r[3]) for r in providers.received] == [("nan", b"re-encoded"), ("groq", b"re-encoded")]
    assert not ffmpeg.outputs[0].exists()
    assert not list(config.data_dir().glob("openai-*"))


@pytest.mark.parametrize("status", [400, 503])
def test_the_encoded_file_is_removed_when_every_provider_fails(client, providers, ffmpeg, status):
    providers.statuses.update(nan=status, groq=503)
    assert upload(client, b"x" * 101).status_code == (400 if status == 400 else 502)
    assert len(ffmpeg.outputs) == 1
    assert not list(config.data_dir().glob("openai-*"))


def test_an_audio_ffmpeg_cannot_read_is_still_a_502(client, providers, ffmpeg):
    ffmpeg.broken = True
    response = upload(client, b"x" * 101)
    assert response.status_code == 502
    assert response.json()["error"]["message"] == "nan did not answer; groq did not answer"
    assert providers.received == []
    assert not list(config.data_dir().glob("openai-*"))


def test_the_limit_itself_is_sent_as_it_is(client, providers, ffmpeg):
    assert upload(client, b"x" * 100).status_code == 200
    assert ffmpeg.inputs == []
    assert providers.received[0][3] == b"x" * 100


def test_certificates_are_loaded_once_and_still_verified(client, providers, monkeypatch):
    whisper_pipeline._tls_context.cache_clear()
    used = []
    real_init = httpx.HTTPTransport.__init__

    def init(self, *args, **kwargs):
        used.append(kwargs.get("verify"))
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.HTTPTransport, "__init__", init)
    upload(client, b"x")
    upload(client, b"x")
    assert len(used) == 2 and used[0] is used[1]
    assert used[0].verify_mode == ssl.CERT_REQUIRED
    assert used[0].check_hostname
