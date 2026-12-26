"""Whisper transcription pipeline vendored from yt-channel-whisper.

Adapted from tools/channel_index.py and tools/transcribe_channel.py:
- No sys.exit anywhere: failures raise exceptions or return None so worker
  threads can mark jobs failed properly.
- index_channel returns an in-memory list[dict] instead of writing JSONL.
- process_video accepts an on_progress(event, ok, error) callback invoked
  when a video finishes (successfully or after the last retry). ``event``
  is the VideoTask that was processed.
- tqdm removed; logging kept.
"""
import json
import logging
import re
import ssl
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator, Optional
from urllib.parse import parse_qs, urlsplit, urlunsplit

import httpx

from app import config

logger = logging.getLogger(__name__)

# Safe upload ceiling shared by every OpenAI-compatible provider. Above it the
# audio is re-encoded to 16 kHz mono MP3 before upload. ponytail: no chunking —
# add segment-merge chunking if a provider ever 413s below this size.
AUDIO_API_SIZE_THRESHOLD = 24_000_000


@dataclass
class TranscriptionConfig:
    """Configuration for transcription service."""
    base_url: str
    model: str
    language: str
    timeout: int
    provider: str = "nan"
    endpoint: str = "/audio/transcriptions"
    api_key: str | None = None
    groq_api_key: str | None = None
    groq_model: str = "whisper-large-v3-turbo"
    # None keeps the Groq SDK default.
    max_retries: int | None = None


@dataclass(frozen=True)
class UploadedAudio:
    """Audio the web server already holds, sent as it is instead of copied to a path.

    Whoever created ``file`` closes it. It must not exceed AUDIO_API_SIZE_THRESHOLD:
    re-encoding needs a real path.
    """
    name: str
    file: BinaryIO


@dataclass
class VideoTask:
    """Video processing task."""
    video_id: str
    title: str
    url: str
    output_dir: Path


def sanitize_filename(filename: str) -> str:
    """Sanitize filenames for Windows compatibility."""
    invalid_chars = '<>:"|?*\\/'
    for char in invalid_chars:
        filename = filename.replace(char, "_")
    # Limit length
    if len(filename) > 200:
        filename = filename[:200]
    return filename


_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
}
_VIDEO_PATHS = {"shorts", "live", "embed", "v", "clip"}
_NON_VIDEO_PATHS = {
    "channel",
    "c",
    "user",
    "playlist",
    "feed",
    "hashtag",
    "results",
}


def normalize_channel_url(channel_url: str) -> str:
    """Point YouTube channel roots at the videos tab without touching URLs."""
    parsed = urlsplit(channel_url)
    if (parsed.hostname or "").lower() not in _YOUTUBE_HOSTS:
        return channel_url

    segments = [segment for segment in parsed.path.split("/") if segment]
    is_channel_root = (
        len(segments) == 1 and segments[0].startswith("@")
    ) or (
        len(segments) == 2 and segments[0] in {"channel", "c", "user"}
    )
    if not is_channel_root:
        return channel_url

    normalized_path = "/" + "/".join((*segments, "videos"))
    return urlunsplit((
        parsed.scheme,
        parsed.netloc,
        normalized_path,
        parsed.query,
        parsed.fragment,
    ))


def _is_youtube_video_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    parsed = urlsplit(value)
    host = (parsed.hostname or "").lower()
    segments = [segment for segment in parsed.path.split("/") if segment]
    if host == "youtu.be":
        return bool(segments)
    if host not in _YOUTUBE_HOSTS:
        return False
    if parsed.path.rstrip("/") == "/watch":
        return bool(parse_qs(parsed.query).get("v"))
    return bool(segments and segments[0] in _VIDEO_PATHS and len(segments) > 1)


def _is_clearly_non_video_entry(entry: dict[str, Any]) -> bool:
    entry_type = str(entry.get("_type") or "").lower()
    if entry_type in {"channel", "playlist", "collection"}:
        return True

    urls = [
        entry.get("webpage_url"),
        entry.get("original_url"),
        entry.get("url"),
    ]
    if any(_is_youtube_video_url(value) for value in urls):
        return False

    for value in urls:
        if not isinstance(value, str):
            continue
        parsed = urlsplit(value)
        host = (parsed.hostname or "").lower()
        if host not in _YOUTUBE_HOSTS and host != "youtu.be":
            continue
        segments = [segment for segment in parsed.path.split("/") if segment]
        if not segments:
            return True
        if parsed.path.rstrip("/") == "/watch":
            return True
        if segments[0].startswith("@") or segments[0] in _NON_VIDEO_PATHS:
            return True
        if segments[0] in _VIDEO_PATHS and len(segments) == 1:
            return True
    return False


def _summarize_error(error: Any, limit: int = 500) -> str:
    """Keep yt-dlp errors useful without storing logs, URLs, or credentials."""
    text = str(error or "")
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    text = re.sub(r"https?://\S+", "<url>", text)
    text = re.sub(
        r"(?i)\b(cookie|authorization|token|password|secret)(?:\s*[=:]\s*)\S+",
        r"\1=<redacted>",
        text,
    )
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    summary = " ".join(lines[-3:])
    if len(summary) > limit:
        return summary[: limit - 3].rstrip() + "..."
    return summary


def index_channel(channel_url: str) -> list[dict[str, Any]]:
    """
    Index all videos from a YouTube channel using yt-dlp.

    Args:
        channel_url: YouTube channel URL (videos page)

    Returns:
        List of video dicts (video_id, title, url, upload_date, duration,
        view_count, channel, channel_id). upload_date/duration/view_count
        may be None.

    Raises:
        RuntimeError: if yt-dlp fails or its output cannot be parsed.
    """
    channel_url = normalize_channel_url(channel_url)
    logger.info(f"Indexing channel: {channel_url}")

    # Invoke yt-dlp through the current interpreter so we do not depend on
    # the yt-dlp console script being on PATH (e.g. bare venvs).
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--flat-playlist",
        "--dump-single-json",
        "--skip-download",
        "--no-warnings",
        "--extractor-args", "youtube:skip=authcheck",
        *config.ytdlp_cli_args(channel_url),
        channel_url,
    ]

    logger.debug("Running yt-dlp channel index")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            encoding="utf-8",
        )
    except subprocess.CalledProcessError as e:
        detail = _summarize_error(e.stderr or e.stdout) or f"exit code {e.returncode}"
        raise RuntimeError(f"yt-dlp failed: {detail}") from e
    except FileNotFoundError as e:
        raise RuntimeError(f"could not invoke yt-dlp module: {e}") from e

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"failed to parse yt-dlp JSON output: {e}") from e

    entries = data.get("entries", [])
    if not entries:
        logger.warning("No videos found in channel")
        return []

    logger.info(f"Found {len(entries)} videos")

    # Flat playlist entries often lack channel fields; fall back to the
    # playlist-level metadata.
    default_channel = data.get("channel") or data.get("uploader")
    default_channel_id = data.get("channel_id") or data.get("uploader_id")
    channel_ids = {
        str(value)
        for value in (default_channel_id,)
        if value
    }
    channel_ids.update(
        str(value)
        for entry in entries
        if isinstance(entry, dict)
        for value in (entry.get("channel_id"), entry.get("uploader_id"))
        if value
    )

    videos: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            # Skip None and other non-entry values from partial extractor output.
            continue

        video_id = entry.get("id")
        if not video_id:
            logger.warning("Skipping entry without ID")
            continue
        video_id = str(video_id)
        if video_id in channel_ids or _is_clearly_non_video_entry(entry):
            logger.debug("Skipping non-video entry: %s", video_id)
            continue

        entry_urls = [
            entry.get("webpage_url"),
            entry.get("original_url"),
            entry.get("url"),
        ]
        video_url = next(
            (value for value in entry_urls if _is_youtube_video_url(value)),
            None,
        )
        if not video_url:
            raw_url = entry.get("url")
            video_url = raw_url if isinstance(raw_url, str) and "://" in raw_url else None
        video_url = video_url or f"https://www.youtube.com/watch?v={video_id}"

        videos.append({
            "video_id": video_id,
            "title": entry.get("title", "Unknown"),
            "url": video_url,
            "upload_date": entry.get("upload_date"),
            "duration": entry.get("duration"),
            "view_count": entry.get("view_count"),
            "channel": entry.get("channel") or default_channel,
            "channel_id": entry.get("channel_id") or default_channel_id,
        })

    return videos


def load_videos(input_path: Path) -> list[dict[str, Any]]:
    """Load videos from JSONL file.

    Raises:
        FileNotFoundError: if the input file does not exist.
    """
    videos = []

    if not input_path.exists():
        raise FileNotFoundError(f"input file not found: {input_path}")

    with input_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                video = json.loads(line)
                videos.append(video)
            except json.JSONDecodeError as e:
                logger.warning(f"Skipping invalid JSON at line {line_num}: {e}")

    logger.info(f"Loaded {len(videos)} videos from {input_path}")
    return videos


def download_audio(video_url: str, output_path: Path, cache_dir: Path) -> bool | str:
    """
    Download audio from YouTube video using yt-dlp.

    Args:
        video_url: YouTube video URL
        output_path: Path to save audio file
        cache_dir: Cache directory for yt-dlp

    Returns:
        True if successful, otherwise a useful yt-dlp error string
    """
    if output_path.exists():
        logger.debug(f"Audio already exists: {output_path}")
        return True

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Use yt-dlp to download best audio (via the current interpreter, so the
    # yt-dlp console script does not need to be on PATH).
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "-f", "bestaudio/best",
        "-x",  # Extract audio
        "--audio-format", "mp3",
        "--audio-quality", "0",  # Best quality
        "-o", str(output_path.with_suffix(".%(ext)s")),
        "--cache-dir", str(cache_dir),
        "--no-warnings",
        "--no-playlist",
        *config.ytdlp_cli_args(video_url),
        video_url,
    ]

    logger.debug("Downloading audio with yt-dlp")

    try:
        subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            encoding="utf-8",
        )

        # yt-dlp adds .mp3 extension
        actual_path = output_path.with_suffix(".mp3")
        if actual_path != output_path:
            actual_path.rename(output_path)

        if output_path.exists():
            logger.debug(f"Downloaded: {output_path}")
            return True
        else:
            logger.error(f"Download completed but file not found: {output_path}")
            return "download completed but audio file was not found"

    except subprocess.CalledProcessError as e:
        detail = _summarize_error(e.stderr or e.stdout) or f"exit code {e.returncode}"
        error = f"Audio download failed: {detail}"
        logger.error(error)
        return error
    except Exception as e:
        detail = _summarize_error(e) or "unknown download error"
        error = f"Audio download error: {detail}"
        logger.error(error)
        return error


def _check_language(result: dict[str, Any], requested: str) -> None:
    detected_lang = result.get("language", "unknown")
    logger.info(
        f"Transcription successful: {len(result.get('text', ''))} chars, "
        f"detected_language={detected_lang}"
    )
    # Warn if language mismatch
    if detected_lang != requested and detected_lang != "unknown":
        logger.warning(
            f"Language mismatch! Requested={requested}, Detected={detected_lang}"
        )


@contextmanager
def _open_audio(audio: Path | UploadedAudio) -> Iterator[BinaryIO]:
    """The audio from its first byte, also when another provider already read it."""
    if isinstance(audio, UploadedAudio):
        audio.file.seek(0)
        yield audio.file
    else:
        with audio.open("rb") as audio_file:
            yield audio_file


@lru_cache(maxsize=1)
def _tls_context() -> ssl.SSLContext:
    """httpx's default context, built once: loading the CA bundle takes longer
    than everything else this service does for a small audio."""
    return httpx.create_ssl_context()


def transcribe_audio_openai_compatible(
    audio_path: Path | UploadedAudio,
    config: TranscriptionConfig,
    client: httpx.Client,
    prompt: str | None = None,
    granularities: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Transcribe through an OpenAI-compatible endpoint. Raises on failure."""
    url = f"{config.base_url.rstrip('/')}{config.endpoint}"
    headers = (
        {"Authorization": f"Bearer {config.api_key}"} if config.api_key else None
    )

    logger.debug(f"Transcribing via OpenAI-compatible API: {url}")

    with _open_audio(audio_path) as audio_file:
        files = {"file": (audio_path.name, audio_file, "audio/mpeg")}
        data: dict[str, Any] = {
            "model": config.model,
            "response_format": "verbose_json",
        }
        if config.language:
            data["language"] = config.language
        if prompt:
            data["prompt"] = prompt
        if granularities:
            data["timestamp_granularities[]"] = list(granularities)

        logger.info(
            f"Sending transcription request: model={config.model}, "
            f"language={config.language or 'auto'}"
        )

        response = client.post(
            url,
            files=files,
            data=data,
            headers=headers,
            timeout=config.timeout,
        )
        response.raise_for_status()

        result = response.json()
        _check_language(result, config.language)
        return result


def _serialize_groq_value(value: Any) -> Any:
    """Convert Groq SDK/Pydantic values into JSON-compatible Python values."""
    if isinstance(value, dict):
        return {key: _serialize_groq_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_serialize_groq_value(item) for item in value]
    if hasattr(value, "to_dict"):
        return _serialize_groq_value(value.to_dict())
    if hasattr(value, "model_dump"):
        return _serialize_groq_value(value.model_dump())
    return value


def _normalize_groq_response(response: Any) -> dict[str, Any]:
    """Normalize the Groq response to the pipeline's existing dict shape."""
    payload = _serialize_groq_value(response)
    if not isinstance(payload, dict):
        raise TypeError("Groq transcription response was not an object")

    result = {
        "text": payload.get("text", ""),
        "segments": payload.get("segments") or [],
        "language": payload.get("language"),
        "duration": payload.get("duration"),
    }
    if payload.get("words"):
        result["words"] = payload["words"]
    return result


def _prepare_audio_for_api(audio_path: Path) -> tuple[Path, Path | None]:
    """Create a smaller mono MP3 when the source exceeds the safe upload limit."""
    if audio_path.stat().st_size <= AUDIO_API_SIZE_THRESHOLD:
        return audio_path, None

    temporary_file = tempfile.NamedTemporaryFile(
        prefix="api-audio-",
        suffix=".mp3",
        dir=audio_path.parent,
        delete=False,
    )
    temporary_path = Path(temporary_file.name)
    temporary_file.close()

    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(audio_path),
                "-map",
                "0:a:0",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "64k",
                str(temporary_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        temporary_path.unlink(missing_ok=True)
        logger.error("Audio preparation failed")
        raise RuntimeError("Audio preparation failed") from exc

    return temporary_path, temporary_path


def transcribe_audio_groq(
    audio_path: Path | UploadedAudio,
    config: TranscriptionConfig,
    prompt: str | None = None,
    granularities: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Transcribe through the official Groq Python SDK. Raises on failure."""
    # Import lazily so the Nan path does not depend on the optional SDK
    # being importable during local/test-only use.
    from groq import Groq

    options: dict[str, Any] = {
        "api_key": config.groq_api_key,
        "timeout": config.timeout,
    }
    if config.max_retries is not None:
        options["max_retries"] = config.max_retries
    client = Groq(**options)
    request: dict[str, Any] = {
        "model": config.groq_model,
        "response_format": "verbose_json",
        "timestamp_granularities": list(granularities) or ["segment"],
    }
    if config.language:
        request["language"] = config.language
    if prompt:
        request["prompt"] = prompt
    with _open_audio(audio_path) as audio_file:
        # An upload's file carries no name of its own: give it to the SDK alongside.
        file = (audio_path.name, audio_file) if isinstance(audio_path, UploadedAudio) else audio_file
        response = client.audio.transcriptions.create(file=file, **request)

    result = _normalize_groq_response(response)
    _check_language(result, config.language)
    return result


def transcribe_audio_nan(
    audio_path: Path | UploadedAudio,
    config: TranscriptionConfig,
    prompt: str | None = None,
    granularities: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Transcribe through Nan Builders' OpenAI-compatible Whisper API."""
    with httpx.Client(verify=_tls_context()) as client:
        return transcribe_audio_openai_compatible(
            audio_path, config, client, prompt, granularities
        )


# Another provider may well succeed where this status failed: bad or exhausted
# key, rate limit, provider outage. Any other status is our request's fault.
_FALLBACK_STATUSES = {401, 402, 403, 408, 429}


# A key the provider rejected (bad or out of credit) stays so for a while:
# start with the other provider instead of wasting a call on every audio.
_REJECTED_STATUSES = {401, 402}
_REJECTED_SECONDS = 3600
_rejected_until: dict[str, float] = {}


class TranscriptionError(Exception):
    """Every usable provider failed. Carries no provider response body."""

    def __init__(self, message: str, status: int | None) -> None:
        super().__init__(message)
        self.status = status


def _status_of(error: Exception) -> int | None:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code
    return getattr(error, "status_code", None)


def provider_chain(config: TranscriptionConfig) -> list[str]:
    """The configured provider first, then the other one; only those with a key."""
    keys = {"nan": config.api_key, "groq": config.groq_api_key}
    first = "groq" if config.provider.strip().lower() == "groq" else "nan"
    order = [first, "nan" if first == "groq" else "groq"]
    usable = [name for name in order if keys[name]]
    now = time.monotonic()
    # Stable sort: a rejected provider goes last, it is never dropped.
    return sorted(usable, key=lambda name: _rejected_until.get(name, 0) > now)


def transcribe_with_fallback(
    audio_path: Path | UploadedAudio,
    config: TranscriptionConfig,
    prompt: str | None = None,
    granularities: tuple[str, ...] = (),
) -> dict[str, Any]:
    """
    Transcribe with the configured provider, falling back to the other one.

    A file over the upload limit is re-encoded once and both providers share it.

    Raises:
        TranscriptionError: status None means no provider has a key.
    """
    failures: list[str] = []
    status: int | None = None
    prepared: Path | UploadedAudio | None = None
    temporary_path: Path | None = None
    try:
        for name in provider_chain(config):
            call = transcribe_audio_groq if name == "groq" else transcribe_audio_nan
            try:
                if prepared is None:
                    if isinstance(audio_path, Path):
                        prepared, temporary_path = _prepare_audio_for_api(audio_path)
                    else:
                        prepared = audio_path
                result = call(prepared, config, prompt, granularities)
                _rejected_until.pop(name, None)
                return result
            except Exception as error:
                status = _status_of(error)
                if status in _REJECTED_STATUSES:
                    _rejected_until[name] = time.monotonic() + _REJECTED_SECONDS
                detail = f"returned {status}" if status else "did not answer"
                failures.append(f"{name} {detail}")
                logger.error(f"Transcription provider {name} {detail} ({type(error).__name__})")
                if status and status < 500 and status not in _FALLBACK_STATUSES:
                    raise TranscriptionError("; ".join(failures), status) from error
                status = status or 502
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    if not failures:
        raise TranscriptionError("no transcription provider is configured", None)
    raise TranscriptionError("; ".join(failures), status)


def transcribe_audio(
    audio_path: Path,
    config: TranscriptionConfig,
) -> Optional[dict[str, Any]]:
    """
    Transcribe audio for the channel pipeline.

    Returns:
        Transcription result dict or None if failed
    """
    try:
        return transcribe_with_fallback(audio_path, config)
    except TranscriptionError as error:
        logger.error(f"Transcription failed: {error}")
        return None


def format_timestamp(seconds: float) -> str:
    """Format seconds to SRT timestamp format (HH:MM:SS,mmm)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def generate_srt(segments: list[dict[str, Any]]) -> str:
    """Generate SRT subtitle format from segments."""
    srt_lines = []

    for i, segment in enumerate(segments, 1):
        start = segment.get("start", 0)
        end = segment.get("end", 0)
        text = segment.get("text", "").strip()

        if not text:
            continue

        srt_lines.append(f"{i}")
        srt_lines.append(f"{format_timestamp(start)} --> {format_timestamp(end)}")
        srt_lines.append(text)
        srt_lines.append("")  # Empty line between subtitles

    return "\n".join(srt_lines)


def save_transcription(
    result: dict[str, Any],
    output_dir: Path,
    video_id: str,
    title: str,
) -> None:
    """
    Save transcription results to files.

    Args:
        result: Transcription result from API
        output_dir: Output directory for this video
        video_id: Video ID
        title: Video title
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Extract text
    text = result.get("text", "")

    # Save plain text
    txt_path = output_dir / "transcript.txt"
    txt_path.write_text(text, encoding="utf-8")
    logger.debug(f"Saved text: {txt_path}")

    # Save JSON with metadata
    json_data = {
        "video_id": video_id,
        "title": title,
        "text": text,
        "segments": result.get("segments", []),
        "language": result.get("language"),
        "duration": result.get("duration"),
    }
    json_path = output_dir / "transcript.json"
    json_path.write_text(
        json.dumps(json_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.debug(f"Saved JSON: {json_path}")

    # Generate and save SRT if segments available
    segments = result.get("segments", [])
    if segments:
        srt_content = generate_srt(segments)
        srt_path = output_dir / "transcript.srt"
        srt_path.write_text(srt_content, encoding="utf-8")
        logger.debug(f"Saved SRT: {srt_path}")
    else:
        logger.warning("No segments available for SRT generation")


def process_video(
    task: VideoTask,
    config: TranscriptionConfig,
    cache_dir: Path,
    delete_audio: bool = True,
    skip_existing: bool = False,
    retries: int = 3,
    retry_backoff: float = 5.0,
    on_progress: Optional[Callable[[VideoTask, bool, Optional[str]], None]] = None,
) -> tuple[str, bool, Optional[str]]:
    """
    Process a single video: download audio and transcribe.

    Args:
        task: Video task
        config: Transcription configuration
        cache_dir: Cache directory
        delete_audio: Whether to delete audio after processing
        skip_existing: Whether to skip if outputs exist
        retries: Number of retries on failure
        retry_backoff: Backoff time between retries (seconds)
        on_progress: Optional callback invoked as
            on_progress(task, ok, error) when the video reaches a final state.

    Returns:
        Tuple of (video_id, success, error_message)
    """
    def _finish(ok: bool, error: Optional[str]) -> tuple[str, bool, Optional[str]]:
        if on_progress is not None:
            try:
                on_progress(task, ok, error)
            except Exception:
                logger.exception("on_progress callback failed")
        return (task.video_id, ok, error)

    # Check if already processed
    txt_path = task.output_dir / "transcript.txt"
    json_path = task.output_dir / "transcript.json"

    if skip_existing and txt_path.exists() and json_path.exists():
        logger.info(f"Skipping {task.video_id} (already processed)")
        return _finish(True, None)

    logger.info(f"Processing: {task.title[:50]}...")

    # Download audio
    audio_path = task.output_dir / "audio.mp3"

    for attempt in range(retries):
        if attempt > 0:
            logger.info(f"Retry {attempt}/{retries - 1} for {task.video_id}")
            time.sleep(retry_backoff * attempt)

        # Download
        download_result = download_audio(task.url, audio_path, cache_dir)
        if download_result is not True:
            if attempt == retries - 1:
                error = (
                    download_result
                    if isinstance(download_result, str)
                    else "Audio download failed"
                )
                return _finish(False, error)
            continue

        # Transcribe
        result = transcribe_audio(audio_path, config)
        if result is None:
            if attempt == retries - 1:
                return _finish(False, "Transcription failed")
            continue

        # Save results
        try:
            save_transcription(result, task.output_dir, task.video_id, task.title)
        except Exception as e:
            logger.error(f"Failed to save results: {e}")
            if attempt == retries - 1:
                return _finish(False, f"Save failed: {e}")
            continue

        # Clean up audio if requested
        if delete_audio and audio_path.exists():
            audio_path.unlink()
            logger.debug(f"Deleted audio: {audio_path}")

        return _finish(True, None)

    return _finish(False, "Max retries exceeded")
