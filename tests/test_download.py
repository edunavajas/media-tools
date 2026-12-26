"""Download job flow with a fake YoutubeDL, plus TTL expiry."""
import asyncio
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app import downloader, main, workers
from tests.conftest import AUTH_HEADERS

FAKE_FILE_BYTES = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 2048


@pytest.fixture(autouse=True)
def ffprobe_reports_h264(monkeypatch):
    """Keep the codec guard from probing fake files with a real ffprobe.

    Tests that exercise the guard re-patch ``downloader.subprocess.run`` with
    the same monkeypatch instance, which overrides this.
    """

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="h264\n", stderr="")

    monkeypatch.setattr(downloader.subprocess, "run", fake_run)


class FakeYoutubeDL:
    """Stands in for yt_dlp.YoutubeDL: fires hooks, writes the mp4."""

    def __init__(self, opts):
        self.opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def extract_info(self, url, download=True):
        info = {
            "title": "Fake video",
            "extractor": "generic",
            "duration": 12,
            "filesize": len(FAKE_FILE_BYTES),
            "thumbnail": "https://example.com/thumb.jpg",
        }
        if not download:
            return info

        out_dir = Path(self.opts["outtmpl"]).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / "Fake video [abc123].mp4"

        for hook in self.opts["progress_hooks"]:
            hook({
                "status": "downloading",
                "downloaded_bytes": len(FAKE_FILE_BYTES) // 2,
                "total_bytes": len(FAKE_FILE_BYTES),
                "speed": 1024.0,
                "eta": 1,
                "filename": str(target),
            })

        target.write_bytes(FAKE_FILE_BYTES)

        for hook in self.opts["progress_hooks"]:
            hook({
                "status": "finished",
                "downloaded_bytes": len(FAKE_FILE_BYTES),
                "total_bytes": len(FAKE_FILE_BYTES),
                "filename": str(target),
            })

        info["requested_downloads"] = [{"filepath": str(target)}]
        return info


class CapturingYoutubeDL(FakeYoutubeDL):
    """FakeYoutubeDL that records the opts it was built with."""

    last_opts: dict = {}

    def __init__(self, opts):
        CapturingYoutubeDL.last_opts = opts
        super().__init__(opts)


class FailingYoutubeDL(FakeYoutubeDL):
    """FakeYoutubeDL whose extraction always fails."""

    def extract_info(self, url, download=True):
        raise downloader.yt_dlp.utils.DownloadError("extractor exploded")


def _mock_ydl(monkeypatch):
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", FakeYoutubeDL)


def test_download_job_happy_path(client, monkeypatch):
    _mock_ydl(monkeypatch)

    resp = client.post(
        "/download",
        json={"url": "https://example.com/watch?v=abc123"},
        headers=AUTH_HEADERS,
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    state = client.get(f"/download/{job_id}", headers=AUTH_HEADERS).json()
    assert state["status"] == "done"
    assert state["percent"] == 100.0
    metadata = state["metadata"]
    assert metadata["title"] == "Fake video"
    assert metadata["extractor"] == "generic"
    assert metadata["duration"] == 12
    assert metadata["filesize"] == len(FAKE_FILE_BYTES)
    assert metadata["thumbnail"] == "https://example.com/thumb.jpg"

    resp = client.get(f"/download/{job_id}/file", headers=AUTH_HEADERS)
    assert resp.status_code == 200
    assert resp.content == FAKE_FILE_BYTES
    assert client.get(
        f"/download/{job_id}/file", headers=AUTH_HEADERS
    ).status_code == 404


def test_download_rejects_non_http(client):
    resp = client.post(
        "/download", json={"url": "file:///etc/passwd"}, headers=AUTH_HEADERS
    )
    assert resp.status_code == 400


def test_download_not_found(client):
    resp = client.get("/download/nope", headers=AUTH_HEADERS)
    assert resp.status_code == 404


def test_supported_sites(client):
    resp = client.get("/download/supported", headers=AUTH_HEADERS)
    assert resp.status_code == 200
    body = resp.json()
    names = {s["name"] for s in body["sites"]}
    assert "YouTube" in names
    assert "TikTok" in names
    assert any("youtube.com" in s["domains"] for s in body["sites"])
    assert "1000+" in body["note"]


def test_ttl_expiry_makes_file_gone(client, monkeypatch):
    _mock_ydl(monkeypatch)

    resp = client.post(
        "/download",
        json={"url": "https://example.com/watch?v=abc123"},
        headers=AUTH_HEADERS,
    )
    job_id = resp.json()["job_id"]
    # Forge finished_at 3h in the past and run the cleaner.
    store = main.get_store()
    old = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    with store._lock:
        store._conn.execute(
            "UPDATE jobs SET finished_at = ? WHERE id = ?", (old, job_id)
        )
        store._conn.commit()

    output_dir = Path(store.get_job(job_id)["output_dir"])
    assert output_dir.exists()

    expired = workers.cleanup_expired_jobs(store)
    assert expired == 1
    assert not output_dir.exists()

    job = client.get(f"/jobs/{job_id}", headers=AUTH_HEADERS).json()
    assert job["status"] == "expired"

    resp = client.get(f"/download/{job_id}/file", headers=AUTH_HEADERS)
    assert resp.status_code == 410


def test_ttl_cleaner_interval_is_bounded():
    assert 0 < workers.CLEANER_INTERVAL_SECONDS <= 60


def test_download_keeps_file_when_stream_is_interrupted(client, monkeypatch):
    _mock_ydl(monkeypatch)
    job_id = client.post(
        "/download",
        json={"url": "https://example.com/watch?v=abc123"},
        headers=AUTH_HEADERS,
    ).json()["job_id"]
    store = main.get_store()
    output_dir = Path(store.get_job(job_id)["output_dir"])
    response = main.get_download_file(job_id)
    stream = response.body_iterator
    asyncio.run(stream.__anext__())
    asyncio.run(stream.aclose())
    assert next(output_dir.glob("*.mp4")).exists()
    assert output_dir.exists()


def test_ytdlp_options_are_opt_in(monkeypatch, tmp_path):
    monkeypatch.setenv("YTDLP_COOKIES_FILE", "/run/secrets/youtube-cookies.txt")
    monkeypatch.setenv("YTDLP_PROXY", "http://proxy.test:8080")
    captured = {}

    class CapturingYoutubeDL(FakeYoutubeDL):
        def __init__(self, opts):
            captured.update(opts)
            super().__init__(opts)

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", CapturingYoutubeDL)
    downloader.download_video("https://example.com/watch?v=abc123", tmp_path)
    assert captured["js_runtimes"] == {"deno": {}}
    assert captured["cookiefile"] == "/run/secrets/youtube-cookies.txt"
    assert captured["proxy"] == "http://proxy.test:8080"


# ---------------------------------------------------------------- codec guard


def test_format_selector_pins_h264_and_aac(monkeypatch, tmp_path):
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", CapturingYoutubeDL)

    downloader.download_video("https://example.com/watch?v=abc123", tmp_path)

    fmt = CapturingYoutubeDL.last_opts["format"]
    # Both H.264 label spellings: YouTube reports "avc1", TikTok "h264".
    assert "bv*[vcodec^=avc1]+ba[acodec^=mp4a]" in fmt
    assert "bv*[vcodec^=h264]+ba[acodec^=aac]" in fmt
    assert "b[vcodec^=avc1]" in fmt
    assert "b[vcodec^=h264]" in fmt
    assert "best[ext=mp4]" not in fmt
    # no silent codec-agnostic tail: every branch pins a codec
    assert not fmt.endswith("/best")
    assert not fmt.endswith("/b")


class FormatUnavailableThenOkYoutubeDL(FakeYoutubeDL):
    """Fails once with the pinned format, succeeds with the fallback."""

    instances: list["FormatUnavailableThenOkYoutubeDL"] = []

    def __init__(self, opts):
        super().__init__(opts)
        self.opts = opts
        FormatUnavailableThenOkYoutubeDL.instances.append(self)

    def extract_info(self, url, download=True):
        if self.opts["format"] != downloader.FALLBACK_FORMAT:
            raise downloader.yt_dlp.utils.DownloadError(
                "ERROR: [TikTok] 123: Requested format is not available. "
                "Use --list-formats for a list of available formats"
            )
        return super().extract_info(url, download=True)


def test_format_unavailable_retries_with_permissive_format(monkeypatch, tmp_path):
    # TikTok labels H.264 as "h264", so a "no avc1" failure must not kill the
    # job: one codec-agnostic retry recovers it (regression: prod outage).
    FormatUnavailableThenOkYoutubeDL.instances = []
    monkeypatch.setattr(
        downloader.yt_dlp, "YoutubeDL", FormatUnavailableThenOkYoutubeDL
    )

    path, metadata = downloader.download_video(
        "https://example.com/watch?v=abc123", tmp_path
    )

    assert metadata["title"] == "Fake video"
    formats = [i.opts["format"] for i in FormatUnavailableThenOkYoutubeDL.instances]
    assert formats == [downloader.DOWNLOAD_FORMAT, downloader.FALLBACK_FORMAT]
    # the retry keeps trim/range options
    assert "download_ranges" not in FormatUnavailableThenOkYoutubeDL.instances[1].opts


def test_format_unavailable_retry_keeps_trim_options(monkeypatch, tmp_path):
    FormatUnavailableThenOkYoutubeDL.instances = []
    monkeypatch.setattr(
        downloader.yt_dlp, "YoutubeDL", FormatUnavailableThenOkYoutubeDL
    )

    downloader.download_video(
        "https://example.com/watch?v=abc123",
        tmp_path,
        start_seconds=2.0,
        end_seconds=8.0,
    )

    retry_opts = FormatUnavailableThenOkYoutubeDL.instances[1].opts
    assert "download_ranges" in retry_opts
    assert "[trim-00-00-02-00-00-08]" in retry_opts["outtmpl"]


def test_other_download_errors_do_not_retry(monkeypatch, tmp_path):
    # Only the "format not available" class retries; everything else fails
    # immediately with the original message.
    calls = []

    class OtherErrorYoutubeDL(FakeYoutubeDL):
        def __init__(self, opts):
            super().__init__(opts)
            calls.append(opts["format"])

        def extract_info(self, url, download=True):
            raise downloader.yt_dlp.utils.DownloadError(
                "ERROR: [youtube] abc: Sign in to confirm you're not a bot"
            )

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", OtherErrorYoutubeDL)

    with pytest.raises(RuntimeError, match="Sign in to confirm"):
        downloader.download_video("https://example.com/watch?v=abc123", tmp_path)

    assert calls == [downloader.DOWNLOAD_FORMAT]


def _codec_runner(codecs, ffmpeg_rc=0):
    """subprocess.run fake: ffprobe pops codecs in order, ffmpeg records."""
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd[0])
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=codecs.pop(0) + "\n", stderr=""
            )
        if ffmpeg_rc == 0:
            Path(cmd[-1]).write_bytes(FAKE_FILE_BYTES)
        return subprocess.CompletedProcess(cmd, ffmpeg_rc, stdout="", stderr="boom")

    return fake_run, calls


def test_non_h264_output_is_transcoded(monkeypatch, tmp_path):
    # Regression: prod 2026-11-27 every Instagram post failed with
    # "unsupported video codec 'vp9'" because the fallback format picked VP9.
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", FakeYoutubeDL)
    fake_run, calls = _codec_runner(["vp9", "h264"])
    monkeypatch.setattr(downloader.subprocess, "run", fake_run)

    path, _ = downloader.download_video("https://example.com/watch?v=abc123", tmp_path)

    assert calls == ["ffprobe", "ffmpeg", "ffprobe"]
    assert path.suffix == ".mp4" and path.exists()
    assert not list(tmp_path.glob("*.h264tmp.mp4"))


@pytest.mark.parametrize("ext,codec", [("webm", "vp9"), ("mkv", "h264")])
def test_non_mp4_download_serves_converted_file(client, monkeypatch, ext, codec):
    class OtherContainer(FakeYoutubeDL):
        def extract_info(self, url, download=True):
            info = super().extract_info(url, download)
            entry = info["requested_downloads"][0]
            old = Path(entry["filepath"])
            source = old.with_suffix(f".{ext}")
            old.rename(source)
            old.write_bytes(b"unused intermediate")
            source.write_bytes(b"source")
            entry["filepath"] = str(source)
            info["filesize"] = source.stat().st_size
            return info

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", OtherContainer)
    run, calls = _codec_runner([codec, "h264"])
    monkeypatch.setattr(downloader.subprocess, "run", run)
    result = client.post(
        "/download", json={"url": "https://example.test/clip"}, headers=AUTH_HEADERS
    )
    job_id = result.json()["job_id"]
    job = main.get_store().get_job(job_id)
    assert job["status"] == "done"
    assert job["progress"]["metadata"]["filesize"] == len(FAKE_FILE_BYTES)
    assert calls == ["ffprobe", "ffmpeg", "ffprobe"]
    original = Path(job["output_dir"]) / "Fake video [abc123].mp4"
    assert original.read_bytes() == b"unused intermediate"
    resp = client.get(f"/download/{job_id}/file", headers=AUTH_HEADERS)
    assert resp.status_code == 200 and resp.content == FAKE_FILE_BYTES
    assert resp.headers["content-disposition"].endswith(".mp4")
    assert client.get(f"/download/{job_id}/file", headers=AUTH_HEADERS).status_code == 404


def test_missing_recorded_file_never_serves_another_mp4(client, monkeypatch):
    _mock_ydl(monkeypatch)
    result = client.post(
        "/download", json={"url": "https://example.test/clip"}, headers=AUTH_HEADERS
    )
    job_id = result.json()["job_id"]
    job = main.get_store().get_job(job_id)
    folder = Path(job["output_dir"])
    (folder / job["progress"]["filename"]).rename(folder / "other.mp4")
    assert client.get(f"/download/{job_id}/file", headers=AUTH_HEADERS).status_code == 404


def test_transcode_failure_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", FakeYoutubeDL)
    fake_run, _ = _codec_runner(["av1"], ffmpeg_rc=1)
    monkeypatch.setattr(downloader.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="could not transcode"):
        downloader.download_video("https://example.com/watch?v=abc123", tmp_path)


def test_transcode_that_stays_non_h264_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", FakeYoutubeDL)
    fake_run, _ = _codec_runner(["av1", "av1"])
    monkeypatch.setattr(downloader.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="av1"):
        downloader.download_video("https://example.com/watch?v=abc123", tmp_path)


class _ScriptedYoutubeDL(FakeYoutubeDL):
    """Fails per (url, format, has_cookies) rule, else succeeds."""

    attempts: list = []
    fail_if = staticmethod(lambda url, opts: None)

    def extract_info(self, url, download=True):
        type(self).attempts.append((url, self.opts["format"], "cookiefile" in self.opts))
        msg = type(self).fail_if(url, self.opts)
        if msg:
            raise downloader.yt_dlp.utils.DownloadError(msg)
        return super().extract_info(url, download=True)


def test_vimeo_login_error_retries_with_player_url(monkeypatch, tmp_path):
    # Regression: vimeo.com page URLs fail anonymously with "The web client
    # only works when logged-in"; player.vimeo.com/video/<id> works.
    class VimeoYDL(_ScriptedYoutubeDL):
        attempts = []
        fail_if = staticmethod(
            lambda url, opts: "ERROR: [vimeo] 76979871: The web client only works "
            "when logged-in. Use --cookies" if "player." not in url else None
        )

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", VimeoYDL)
    downloader.download_video("https://vimeo.com/76979871", tmp_path)
    assert [a[0] for a in VimeoYDL.attempts] == [
        "https://vimeo.com/76979871",
        "https://player.vimeo.com/video/76979871",
    ]


def test_vimeo_player_url_keeps_unlisted_hash():
    assert (
        downloader._vimeo_player_url("https://vimeo.com/76979871/abcdef1234")
        == "https://player.vimeo.com/video/76979871?h=abcdef1234"
    )
    assert downloader._vimeo_player_url("https://youtube.com/watch?v=1") is None


def test_vimeo_probe_retries_with_player_url(monkeypatch):
    seen = []

    class ProbeYDL(FakeYoutubeDL):
        def extract_info(self, url, download=True):
            seen.append(url)
            if "player." not in url:
                raise downloader.yt_dlp.utils.DownloadError(
                    "ERROR: [vimeo] 1: The web client only works when logged-in."
                )
            return super().extract_info(url, download=False)

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", ProbeYDL)
    out = downloader.probe_video("https://vimeo.com/76979871")
    assert out["title"] == "Fake video"
    assert seen[-1] == "https://player.vimeo.com/video/76979871"


def test_format_unavailable_last_retry_drops_cookies(monkeypatch, tmp_path):
    # Regression: YouTube 8eA4pXV2Jsw "Requested format is not available" in
    # prod (2026-11-28) with a stale cookie jar.
    class CookieYDL(_ScriptedYoutubeDL):
        attempts = []
        fail_if = staticmethod(
            lambda url, opts: "ERROR: [youtube] x: Requested format is not available."
            if "cookiefile" in opts else None
        )

    monkeypatch.setenv("YTDLP_COOKIES_FILE", "/nonexistent/cookies.txt")
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", CookieYDL)
    downloader.download_video("https://example.com/watch?v=abc123", tmp_path)
    assert [(a[1], a[2]) for a in CookieYDL.attempts] == [
        (downloader.DOWNLOAD_FORMAT, True),
        (downloader.FALLBACK_FORMAT, True),
        (downloader.FALLBACK_FORMAT, False),
    ]


def test_unvalidatable_output_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", FakeYoutubeDL)

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="Invalid data found when processing input"
        )

    monkeypatch.setattr(downloader.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="could not validate"):
        downloader.download_video("https://example.com/watch?v=abc123", tmp_path)


def test_guard_probes_the_final_file_of_a_trim(monkeypatch, tmp_path):
    # The ranged path stream-copies, so the guard must run on the trimmed file
    # too: the probe is reached even when download_ranges is set.
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", CapturingYoutubeDL)
    probed = []

    def fake_run(cmd, **kwargs):
        probed.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, stdout="h264\n", stderr="")

    monkeypatch.setattr(downloader.subprocess, "run", fake_run)

    path, _ = downloader.download_video(
        "https://example.com/watch?v=abc123",
        tmp_path,
        start_seconds=2.0,
        end_seconds=8.0,
    )

    assert "download_ranges" in CapturingYoutubeDL.last_opts
    assert probed == [str(path)]


# ---------------------------------------------------------------- probe


def test_probe_happy_path(client, monkeypatch):
    _mock_ydl(monkeypatch)

    resp = client.post(
        "/download/probe",
        json={"url": "https://example.com/watch?v=abc123"},
        headers=AUTH_HEADERS,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["url"] == "https://example.com/watch?v=abc123"
    assert body["title"] == "Fake video"
    assert body["duration"] == 12.0
    assert body["extractor"] == "generic"
    assert body["thumbnail"] == "https://example.com/thumb.jpg"
    assert body["is_live"] is False


def test_probe_rejects_non_http(client):
    resp = client.post(
        "/download/probe",
        json={"url": "file:///etc/passwd"},
        headers=AUTH_HEADERS,
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "only http/https URLs"


def test_probe_extractor_failure_is_422(client, monkeypatch):
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", FailingYoutubeDL)

    resp = client.post(
        "/download/probe",
        json={"url": "https://example.com/watch?v=abc123"},
        headers=AUTH_HEADERS,
    )
    assert resp.status_code == 422
    assert "yt-dlp probe failed" in resp.json()["detail"]


# ---------------------------------------------------------------- trim ranges


def test_download_with_range_sets_download_ranges(monkeypatch, tmp_path):
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", CapturingYoutubeDL)

    downloader.download_video(
        "https://example.com/watch?v=abc123",
        tmp_path,
        start_seconds=12.0,
        end_seconds=30.0,
    )

    opts = CapturingYoutubeDL.last_opts
    assert "force_keyframes_at_cuts" not in opts
    assert opts["download_ranges"]({}, None) == [
        {"start_time": 12.0, "end_time": 30.0}
    ]
    assert "[trim-00-00-12-00-00-30]" in opts["outtmpl"]


def test_download_open_ended_range_uses_inf(monkeypatch, tmp_path):
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", CapturingYoutubeDL)

    downloader.download_video(
        "https://example.com/watch?v=abc123",
        tmp_path,
        start_seconds=5.0,
    )

    opts = CapturingYoutubeDL.last_opts
    assert opts["download_ranges"]({}, None) == [
        {"start_time": 5.0, "end_time": float("inf")}
    ]
    assert "END" in opts["outtmpl"]


def test_full_video_range_is_not_a_trim(monkeypatch, tmp_path):
    # A "download everything" range (start=0, end=duration) must not trigger the
    # ffmpeg section/merge path: yt-dlp's bare {} marker means "no section".
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", CapturingYoutubeDL)

    downloader.download_video(
        "https://example.com/watch?v=abc123",
        tmp_path,
        start_seconds=0.0,
        end_seconds=969.0,
    )

    ranges = CapturingYoutubeDL.last_opts["download_ranges"]
    assert ranges({"duration": 969}, None) == [{}]
    # duration may be slightly inaccurate; <1s drift still counts as whole video
    assert ranges({"duration": 969.4}, None) == [{}]


def test_open_ended_from_zero_is_not_a_trim(monkeypatch, tmp_path):
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", CapturingYoutubeDL)

    downloader.download_video(
        "https://example.com/watch?v=abc123",
        tmp_path,
        start_seconds=0.0,
    )

    assert CapturingYoutubeDL.last_opts["download_ranges"]({}, None) == [{}]


def test_sub_range_still_trims_when_duration_known(monkeypatch, tmp_path):
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", CapturingYoutubeDL)

    downloader.download_video(
        "https://example.com/watch?v=abc123",
        tmp_path,
        start_seconds=0.0,
        end_seconds=100.0,
    )

    ranges = CapturingYoutubeDL.last_opts["download_ranges"]
    assert ranges({"duration": 969}, None) == [
        {"start_time": 0.0, "end_time": 100.0}
    ]


def test_default_download_has_no_range_and_unchanged_outtmpl(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", CapturingYoutubeDL)

    downloader.download_video("https://example.com/watch?v=abc123", tmp_path)

    opts = CapturingYoutubeDL.last_opts
    assert "download_ranges" not in opts
    assert opts["outtmpl"] == str(
        tmp_path / "%(title).80s [%(id)s].%(ext)s"
    )


def test_download_rejects_end_without_start(client):
    resp = client.post(
        "/download",
        json={"url": "https://example.com/watch?v=abc123", "end_seconds": 10},
        headers=AUTH_HEADERS,
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == (
        "start_seconds is required when end_seconds is set"
    )


def test_download_rejects_end_not_after_start(client):
    resp = client.post(
        "/download",
        json={
            "url": "https://example.com/watch?v=abc123",
            "start_seconds": 30,
            "end_seconds": 10,
        },
        headers=AUTH_HEADERS,
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == (
        "end_seconds must be greater than start_seconds"
    )


def test_download_rejects_range_shorter_than_half_second(client):
    resp = client.post(
        "/download",
        json={
            "url": "https://example.com/watch?v=abc123",
            "start_seconds": 10.0,
            "end_seconds": 10.2,
        },
        headers=AUTH_HEADERS,
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == (
        "trim range must be at least 0.5 seconds"
    )
