"""Transcript job flow with a fake YoutubeDL and mocked Whisper (no network)."""
from pathlib import Path

from app import transcript, whisper_pipeline
from tests.conftest import AUTH_HEADERS

SRT_SAMPLE = (
    "1\n"
    "00:00:00,000 --> 00:00:01,500\n"
    "hola mundo\n"
    "\n"
    "2\n"
    "00:00:01,500 --> 00:00:03,000\n"
    "esto es\n"
)

VTT_SAMPLE = (
    "WEBVTT\n"
    "\n"
    "NOTE a comment that must be ignored\n"
    "\n"
    "00:00:00.000 --> 00:00:01.500 line:90%\n"
    "<c>hola mundo</c>\n"
    "\n"
    "00:01.500 --> 00:03.000\n"
    "<00:00:01.500>esto es\n"
)

FAKE_INFO = {
    "id": "abc",
    "title": "Fake",
    "extractor": "generic",
    "duration": 12.0,
    "thumbnail": None,
    "language": "es",
}


class SubtitleYoutubeDL:
    """Fake yt-dlp that writes an SRT track for the requested video."""

    def __init__(self, opts):
        self.opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def extract_info(self, url, download=True):
        out_dir = Path(self.opts["outtmpl"]).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "abc.srt").write_text(SRT_SAMPLE, encoding="utf-8")
        return dict(FAKE_INFO)


class NoSubtitleYoutubeDL(SubtitleYoutubeDL):
    """Fake yt-dlp whose video carries no subtitle track."""

    def extract_info(self, url, download=True):
        return dict(FAKE_INFO)


def test_parse_subtitle_file_srt(tmp_path):
    path = tmp_path / "sample.srt"
    path.write_text(SRT_SAMPLE, encoding="utf-8")

    assert transcript.parse_subtitle_file(path) == [
        {"start": 0.0, "end": 1.5, "text": "hola mundo"},
        {"start": 1.5, "end": 3.0, "text": "esto es"},
    ]


def test_parse_subtitle_file_vtt(tmp_path):
    path = tmp_path / "sample.vtt"
    path.write_text(VTT_SAMPLE, encoding="utf-8")

    assert transcript.parse_subtitle_file(path) == [
        {"start": 0.0, "end": 1.5, "text": "hola mundo"},
        {"start": 1.5, "end": 3.0, "text": "esto es"},
    ]


def test_parse_subtitle_file_garbage_returns_empty(tmp_path):
    path = tmp_path / "empty.vtt"
    path.write_text("WEBVTT\n\nNOTE nothing here\n", encoding="utf-8")

    assert transcript.parse_subtitle_file(path) == []


def test_transcript_subtitles_path(client, monkeypatch):
    monkeypatch.setattr(transcript.yt_dlp, "YoutubeDL", SubtitleYoutubeDL)

    resp = client.post(
        "/transcript",
        json={"url": "https://example.com/watch?v=abc"},
        headers=AUTH_HEADERS,
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    state = client.get(f"/transcript/{job_id}", headers=AUTH_HEADERS).json()
    assert state["status"] == "done"
    assert state["percent"] == 100.0
    assert state["metadata"]["source"] == "subtitles"
    assert state["metadata"]["title"] == "Fake"

    resp = client.get(
        f"/transcript/{job_id}/file?format=srt", headers=AUTH_HEADERS
    )
    assert resp.status_code == 200
    assert "-->" in resp.text


def test_transcript_whisper_fallback(client, monkeypatch):
    monkeypatch.setattr(transcript.yt_dlp, "YoutubeDL", NoSubtitleYoutubeDL)

    def fake_process_video(
        task,
        cfg,
        cache_dir,
        delete_audio=True,
        skip_existing=False,
        retries=3,
        retry_backoff=5.0,
        on_progress=None,
    ):
        task.output_dir.mkdir(parents=True, exist_ok=True)
        (task.output_dir / "transcript.txt").write_text(
            "whisper text", encoding="utf-8"
        )
        (task.output_dir / "transcript.json").write_text(
            "{}", encoding="utf-8"
        )
        return (task.video_id, True, None)

    monkeypatch.setattr(whisper_pipeline, "process_video", fake_process_video)

    resp = client.post(
        "/transcript",
        json={"url": "https://example.com/watch?v=abc"},
        headers=AUTH_HEADERS,
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    state = client.get(f"/transcript/{job_id}", headers=AUTH_HEADERS).json()
    assert state["status"] == "done"
    assert state["metadata"]["source"] == "whisper"

    resp = client.get(
        f"/transcript/{job_id}/file?format=txt", headers=AUTH_HEADERS
    )
    assert resp.status_code == 200
    assert resp.text == "whisper text"

    assert client.get(
        f"/transcript/{job_id}/file?format=bogus", headers=AUTH_HEADERS
    ).status_code == 422


def test_transcript_rejects_non_http(client):
    resp = client.post(
        "/transcript",
        json={"url": "file:///etc/passwd"},
        headers=AUTH_HEADERS,
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "only http/https URLs"


def test_transcript_job_not_found(client):
    assert client.get("/transcript/nope", headers=AUTH_HEADERS).status_code == 404
