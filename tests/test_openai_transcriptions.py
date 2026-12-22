"""OpenAI-compatible transcription route and provider fallback. No network."""
import sys
from types import SimpleNamespace

import httpx
import pytest

from app import whisper_pipeline
from app.whisper_pipeline import TranscriptionConfig
from tests.conftest import AUTH_HEADERS

PAYLOAD = {
    "text": "hola mundo",
    "segments": [{"start": 0.0, "end": 1.5, "text": "hola mundo"}],
    "language": "es",
    "duration": 1.5,
}


class Providers:
    """Fake Nan (over httpx) and Groq (over its SDK), each with a status."""

    def __init__(self, monkeypatch, nan=200, groq=200):
        self.calls: list[str] = []
        self.sent: dict[str, dict] = {}
        providers = self

        real_post = httpx.Client.post

        def fake_post(client, url, files=None, data=None, headers=None, timeout=None):
            if not str(url).startswith("http://nan.test"):  # the TestClient itself
                return real_post(client, url, files=files, data=data, headers=headers)
            providers.calls.append("nan")
            providers.sent["nan"] = {"data": data, "timeout": timeout}
            request = httpx.Request("POST", url)
            if nan == "down":
                raise httpx.ConnectError("unreachable", request=request)
            body = PAYLOAD if nan == 200 else {"error": "secret provider detail"}
            return httpx.Response(nan, json=body, request=request)

        class StatusError(Exception):
            status_code = groq if isinstance(groq, int) else None

        class Transcriptions:
            def create(self, **kwargs):
                providers.calls.append("groq")
                providers.sent["groq"].update(kwargs)
                if groq != 200:
                    raise StatusError("secret provider detail")
                return dict(PAYLOAD)

        class Groq:
            def __init__(self, **kwargs):
                providers.sent["groq"] = {"client": kwargs}
                self.audio = SimpleNamespace(transcriptions=Transcriptions())

        monkeypatch.setattr(httpx.Client, "post", fake_post)
        monkeypatch.setitem(sys.modules, "groq", SimpleNamespace(Groq=Groq))


@pytest.fixture()
def keys(monkeypatch):
    monkeypatch.setenv("TRANSCRIPTION_PROVIDER", "nan")
    monkeypatch.setenv("GROQ_API_KEY", "unit-test-key")


def post(client, headers=AUTH_HEADERS, **data):
    return client.post(
        "/v1/audio/transcriptions",
        headers=headers,
        files={"file": ("chunk-1.mp3", b"fake mp3", "audio/mpeg")},
        data={"model": "whisper", **data},
    )


def test_requires_the_service_token(client):
    assert post(client, headers={}).status_code == 401
    assert client.get("/v1/models").status_code == 401


def test_lists_the_transcription_model(client):
    response = client.get("/v1/models", headers=AUTH_HEADERS)
    assert response.status_code == 200
    assert [m["id"] for m in response.json()["data"]] == ["whisper"]


def test_verbose_json_from_the_configured_provider(client, keys, monkeypatch):
    fake = Providers(monkeypatch)
    response = post(client, language="es", prompt="n8n, Claude", response_format="verbose_json")
    assert response.status_code == 200
    assert response.json() == PAYLOAD
    assert fake.calls == ["nan"]
    assert fake.sent["nan"]["data"]["prompt"] == "n8n, Claude"
    assert fake.sent["nan"]["data"]["language"] == "es"


@pytest.mark.parametrize("failure", [401, 402, 403, 429, 500, 503, "down"])
def test_falls_back_to_the_other_provider(client, keys, monkeypatch, failure):
    fake = Providers(monkeypatch, nan=failure)
    response = post(client, response_format="verbose_json", prompt="vocabulario")
    assert response.status_code == 200
    assert response.json()["text"] == "hola mundo"
    assert fake.calls == ["nan", "groq"]
    assert fake.sent["groq"]["prompt"] == "vocabulario"
    assert "language" not in fake.sent["groq"]
    # Both attempts must fit inside the caller's five minutes.
    assert fake.sent["groq"]["client"]["timeout"] <= 140
    assert fake.sent["groq"]["client"]["max_retries"] == 0


def test_falls_back_from_groq_to_nan(client, keys, monkeypatch):
    monkeypatch.setenv("TRANSCRIPTION_PROVIDER", "groq")
    fake = Providers(monkeypatch, groq=401)
    assert post(client).status_code == 200
    assert fake.calls == ["groq", "nan"]


def test_a_rejected_request_does_not_try_the_other(client, keys, monkeypatch):
    fake = Providers(monkeypatch, nan=400)
    response = post(client)
    assert response.status_code == 400
    assert fake.calls == ["nan"]
    assert "secret provider detail" not in response.text


def test_without_a_second_key_the_failure_is_reported(client, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("TRANSCRIPTION_PROVIDER", "nan")
    fake = Providers(monkeypatch, nan=401)
    response = post(client)
    assert response.status_code == 502
    assert response.json()["error"]["message"] == "nan returned 401"
    assert fake.calls == ["nan"]


def test_both_failing_is_a_502_without_provider_bodies(client, keys, monkeypatch):
    fake = Providers(monkeypatch, nan=402, groq=429)
    response = post(client)
    assert response.status_code == 502
    assert response.json()["error"]["message"] == "nan returned 402; groq returned 429"
    assert "secret" not in response.text
    assert fake.calls == ["nan", "groq"]


def test_no_provider_configured(client, monkeypatch):
    monkeypatch.delenv("NAN_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert post(client).status_code == 503


def test_other_response_formats_and_word_timestamps(client, keys, monkeypatch):
    fake = Providers(monkeypatch, nan=401)
    assert post(client).json() == {"text": "hola mundo"}
    assert post(client, response_format="text").text == "hola mundo"
    post(client, response_format="verbose_json", **{"timestamp_granularities[]": "word"})
    assert fake.sent["groq"]["timestamp_granularities"] == ["word"]
    assert post(client, response_format="srt").status_code == 400


def test_the_whisper_pipeline_uses_the_same_fallback(tmp_path, monkeypatch):
    fake = Providers(monkeypatch, nan=401)
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fake mp3")
    config = TranscriptionConfig(
        base_url="http://nan.test", model="whisper", language="es", timeout=60,
        api_key="unit-test-key", groq_api_key="unit-test-key",
    )
    result = whisper_pipeline.transcribe_audio(audio, config)
    assert result["text"] == "hola mundo"
    assert fake.calls == ["nan", "groq"]


@pytest.mark.parametrize("failure", [401, 402])
def test_a_rejected_key_is_not_tried_first_for_an_hour(client, keys, monkeypatch, failure):
    fake = Providers(monkeypatch, nan=failure)
    clock = [1000.0]
    monkeypatch.setattr(whisper_pipeline.time, "monotonic", lambda: clock[0])
    post(client)
    fake.calls.clear()
    clock[0] += 3599
    post(client)
    assert fake.calls == ["groq"]
    fake.calls.clear()
    clock[0] += 2
    post(client)
    assert fake.calls == ["nan", "groq"]


def test_the_rejected_provider_is_still_the_last_resort(client, keys, monkeypatch):
    fake = Providers(monkeypatch, nan=401)
    post(client)
    fake = Providers(monkeypatch, groq=500)
    assert post(client).status_code == 200
    assert fake.calls == ["groq", "nan"]


def test_a_rate_limit_is_not_remembered(client, keys, monkeypatch):
    fake = Providers(monkeypatch, nan=429)
    post(client)
    fake.calls.clear()
    post(client)
    assert fake.calls == ["nan", "groq"]
