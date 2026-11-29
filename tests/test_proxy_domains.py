"""Per-domain proxy routing for yt-dlp (Instagram blocks the VPS IP)."""
import pytest

from app import config, downloader

PROXY = "http://100.98.71.95:8888"
IG = "https://www.instagram.com/p/Df2T2UmB2aK/"
YT = "https://www.youtube.com/watch?v=jNQXAC9IVRw"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("YTDLP_PROXY", raising=False)
    monkeypatch.delenv("YTDLP_PROXY_DOMAINS", raising=False)


def test_proxy_alone_keeps_routing_everything(monkeypatch):
    monkeypatch.setenv("YTDLP_PROXY", PROXY)
    assert config.ytdlp_options(YT)["proxy"] == PROXY
    assert config.ytdlp_options()["proxy"] == PROXY
    assert config.ytdlp_cli_args(YT)[-2:] == ["--proxy", PROXY]


def test_domains_route_only_matching_hosts(monkeypatch):
    monkeypatch.setenv("YTDLP_PROXY", PROXY)
    monkeypatch.setenv("YTDLP_PROXY_DOMAINS", "instagram.com, cdninstagram.com")
    assert config.ytdlp_options(IG)["proxy"] == PROXY
    assert config.ytdlp_options("https://instagram.com/reel/x/")["proxy"] == PROXY
    assert "proxy" not in config.ytdlp_options(YT)
    assert "--proxy" not in config.ytdlp_cli_args(YT)
    assert "--proxy" in config.ytdlp_cli_args(IG)


def test_lookalike_hosts_do_not_match(monkeypatch):
    monkeypatch.setenv("YTDLP_PROXY", PROXY)
    monkeypatch.setenv("YTDLP_PROXY_DOMAINS", "instagram.com")
    assert "proxy" not in config.ytdlp_options("https://notinstagram.com/p/x")
    assert "proxy" not in config.ytdlp_options("https://instagram.com.evil.example/")
    assert "proxy" not in config.ytdlp_options()


def test_domains_without_proxy_is_a_noop(monkeypatch):
    monkeypatch.setenv("YTDLP_PROXY_DOMAINS", "instagram.com")
    assert "proxy" not in config.ytdlp_options(IG)


def test_download_and_probe_pass_the_source_url(monkeypatch, tmp_path):
    monkeypatch.setenv("YTDLP_PROXY", PROXY)
    monkeypatch.setenv("YTDLP_PROXY_DOMAINS", "instagram.com")
    seen = []

    class Spy:
        def __init__(self, opts):
            seen.append(opts.get("proxy"))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=True):
            return {"title": "t", "extractor": "x"}

    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", Spy)
    downloader.probe_video(IG)
    downloader.probe_video(YT)
    assert seen == [PROXY, None]
