"""Service configuration loaded from environment variables.

Every getter reads os.environ on each call so tests can monkeypatch env
vars without reloading modules.
"""
import os
from pathlib import Path
from urllib.parse import urlsplit
from typing import Any

from dotenv import load_dotenv

load_dotenv()


def media_tools_token() -> str | None:
    return os.environ.get("MEDIA_TOOLS_TOKEN") or None


def data_dir() -> Path:
    return Path(os.environ.get("DATA_DIR", "/data"))


def nan_base_url() -> str:
    return os.environ.get("NAN_BASE_URL", "https://api.nan.builders/v1")


def nan_api_key() -> str | None:
    return os.environ.get("NAN_API_KEY") or None


def nan_model() -> str:
    return os.environ.get("NAN_MODEL", "whisper")


def transcription_provider() -> str:
    return os.environ.get("TRANSCRIPTION_PROVIDER", "nan").strip().lower()


def groq_api_key() -> str | None:
    return os.environ.get("GROQ_API_KEY") or None


def groq_model() -> str:
    return os.environ.get("GROQ_MODEL", "whisper-large-v3-turbo")


def timeout_seconds() -> int:
    return int(os.environ.get("TIMEOUT_SECONDS", "1800"))


def worker_mode() -> str:
    """"sync" runs jobs inline (used by tests); anything else uses thread pools."""
    return os.environ.get("WORKER_MODE", "async")


def ytdlp_autoupdate() -> bool:
    return os.environ.get("YTDLP_AUTOUPDATE", "0") == "1"


def ytdlp_js_runtime() -> str:
    return os.environ.get("YTDLP_JS_RUNTIME", "deno")


def ytdlp_proxy_domains() -> list[str]:
    """Domains routed through YTDLP_PROXY; empty means every URL."""
    raw = os.environ.get("YTDLP_PROXY_DOMAINS", "")
    return [d.strip().lower().lstrip(".") for d in raw.split(",") if d.strip()]


def ytdlp_proxy_for(url: str | None) -> str | None:
    """Proxy to use for a source URL.

    YTDLP_PROXY alone keeps the legacy behaviour (all traffic). With
    YTDLP_PROXY_DOMAINS only URLs whose host is (a subdomain of) a listed
    domain use it; the proxy then applies to the whole yt-dlp invocation, so
    the CDN downloads of that source go through it too.
    """
    proxy = os.environ.get("YTDLP_PROXY") or None
    if not proxy:
        return None
    domains = ytdlp_proxy_domains()
    if not domains:
        return proxy
    host = (urlsplit(url or "").hostname or "").lower().rstrip(".")
    if any(host == d or host.endswith(f".{d}") for d in domains):
        return proxy
    return None


def ytdlp_socket_timeout() -> int:
    """Seconds without a byte before yt-dlp gives up a connection (default 30)."""
    return int(os.environ.get("YTDLP_SOCKET_TIMEOUT", "30"))


def ytdlp_retries() -> int:
    """Retries for HTTP errors, fragments and extractor requests (default 5)."""
    return int(os.environ.get("YTDLP_RETRIES", "5"))


def transcode_preset() -> str:
    """libx264 preset of the VP9/AV1 -> H.264 fallback (default superfast; the fallback is the slow step of Instagram reels)."""
    return os.environ.get("TRANSCODE_PRESET", "superfast")


def transcode_timeout_seconds() -> int:
    """Hard cap for one ffmpeg transcode (default 30 min)."""
    return int(os.environ.get("TRANSCODE_TIMEOUT_SECONDS", "1800"))


def ytdlp_options(url: str | None = None) -> dict[str, Any]:
    """Return yt-dlp Python API options from the environment."""
    options: dict[str, Any] = {
        "js_runtimes": {ytdlp_js_runtime(): {}},
        # A stalled connection must fail (and retry) instead of hanging the job forever.
        "socket_timeout": ytdlp_socket_timeout(),
        "retries": ytdlp_retries(),
        "fragment_retries": ytdlp_retries(),
        "extractor_retries": 3,
    }
    cookies_file = os.environ.get("YTDLP_COOKIES_FILE")
    proxy = ytdlp_proxy_for(url)
    if cookies_file:
        options["cookiefile"] = cookies_file
    if proxy:
        options["proxy"] = proxy
    return options


def ytdlp_cli_args(url: str | None = None) -> list[str]:
    """Return yt-dlp CLI arguments without exposing secret values."""
    args: list[str] = [
        "--js-runtimes", ytdlp_js_runtime(),
        "--socket-timeout", str(ytdlp_socket_timeout()),
        "--retries", str(ytdlp_retries()),
        "--fragment-retries", str(ytdlp_retries()),
    ]
    cookies_file = os.environ.get("YTDLP_COOKIES_FILE")
    proxy = ytdlp_proxy_for(url)
    if cookies_file:
        args.extend(["--cookies", cookies_file])
    if proxy:
        args.extend(["--proxy", proxy])
    return args
