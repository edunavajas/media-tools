"""yt-dlp must not hang on a stalled socket, and the H.264 fallback must be bounded."""
import subprocess
from pathlib import Path

import pytest

from app import config, downloader


def test_ytdlp_options_carry_timeout_and_retries(monkeypatch):
    for name in ("YTDLP_SOCKET_TIMEOUT", "YTDLP_RETRIES"):
        monkeypatch.delenv(name, raising=False)
    options = config.ytdlp_options("https://www.youtube.com/watch?v=x")
    assert options["socket_timeout"] == 30
    assert options["retries"] == 5
    assert options["fragment_retries"] == 5
    assert options["extractor_retries"] == 3


def test_timeout_and_retries_are_configurable(monkeypatch):
    monkeypatch.setenv("YTDLP_SOCKET_TIMEOUT", "10")
    monkeypatch.setenv("YTDLP_RETRIES", "2")
    options = config.ytdlp_options()
    assert (options["socket_timeout"], options["retries"]) == (10, 2)
    args = config.ytdlp_cli_args()
    assert args[args.index("--socket-timeout") + 1] == "10"
    assert args[args.index("--retries") + 1] == "2"


def test_transcode_is_bounded_and_uses_the_configured_preset(monkeypatch, tmp_path):
    monkeypatch.setenv("TRANSCODE_TIMEOUT_SECONDS", "7")
    monkeypatch.setenv("TRANSCODE_PRESET", "ultrafast")
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"], seen["timeout"] = cmd, kwargs.get("timeout")
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))

    monkeypatch.setattr(downloader.subprocess, "run", fake_run)
    source = tmp_path / "v.mp4"
    source.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="timed out after 7s"):
        downloader._transcode_to_h264(Path(source))
    assert seen["timeout"] == 7
    assert seen["cmd"][seen["cmd"].index("-preset") + 1] == "ultrafast"
    assert not list(tmp_path.glob("*.h264tmp.mp4"))
