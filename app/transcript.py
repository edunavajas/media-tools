"""Single-URL transcripts: existing subtitles first, Whisper as fallback.

``fetch_subtitles`` asks yt-dlp only for the subtitle tracks (no media
download). When the video carries no usable track the caller falls back to
the vendored Whisper pipeline by downloading the audio.
"""
import logging
import re
from pathlib import Path
from typing import Any, Optional

import yt_dlp

from app import config

logger = logging.getLogger(__name__)

# Matches HH:MM:SS.mmm, HH:MM:SS,mmm and MM:SS.mmm. The hours group is
# optional; when absent the leading group is minutes.
_TIMESTAMP_RE = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")
_INLINE_TAG_RE = re.compile(r"<[^>]*>")


def _parse_timestamp(value: str) -> Optional[float]:
    """Convert a subtitle timestamp into seconds, or None if malformed."""
    match = _TIMESTAMP_RE.search(value)
    if match is None:
        return None
    hours, minutes, seconds, millis = match.groups()
    total = int(minutes) * 60 + int(seconds)
    if hours is not None:
        total += int(hours) * 3600
    return total + int(millis) / 1000.0


def parse_subtitle_file(path: Path) -> list[dict[str, Any]]:
    """Parse an SRT or WebVTT file into cue dicts.

    Args:
        path: Path to a ``.srt`` or ``.vtt`` file.

    Returns:
        ``[{"start": float, "end": float, "text": str}]``. Empty cues and
        blocks without a timestamp line are skipped; ``[]`` when nothing
        parses.
    """
    segments: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for block in re.split(r"\r?\n\r?\n", text):
        lines = block.splitlines()
        cue_index = next(
            (i for i, line in enumerate(lines) if "-->" in line), None
        )
        if cue_index is None:
            continue
        start_raw, _, end_raw = lines[cue_index].partition("-->")
        start = _parse_timestamp(start_raw)
        # Drop cue settings that follow the end timestamp (e.g. "line:90%").
        end = _parse_timestamp(end_raw.split()[0]) if end_raw.split() else None
        if start is None or end is None:
            continue
        cue_text = " ".join(
            _INLINE_TAG_RE.sub("", line).strip()
            for line in lines[cue_index + 1:]
        ).strip()
        if not cue_text:
            continue
        segments.append({"start": start, "end": end, "text": cue_text})
    return segments


def fetch_subtitles(
    url: str, output_dir: Path, language: str = "es"
) -> tuple[dict[str, Any], Optional[list[dict[str, Any]]]]:
    """Fetch a video's existing subtitle track with yt-dlp.

    Args:
        url: Video URL (any yt-dlp supported site).
        output_dir: Directory where yt-dlp writes the subtitle files.
        language: Preferred subtitle language; English is tried as a backup.

    Returns:
        ``(info, segments)`` where ``segments`` is None when no subtitle
        parsed (the caller should then fall back to Whisper).

    Raises:
        RuntimeError: if yt-dlp fails or returns no info.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    languages = [language]
    if language != "en":
        languages.append("en")

    ydl_opts: dict[str, Any] = {
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": languages,
        "subtitlesformat": "srt/vtt/best",
        "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "no_warnings": True,
        "quiet": True,
    }
    ydl_opts.update(config.ytdlp_options(url))

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except yt_dlp.utils.DownloadError as e:
        raise RuntimeError(f"yt-dlp subtitle fetch failed: {e}") from e

    if info is None:
        raise RuntimeError("yt-dlp returned no info for the URL")

    for pattern in ("*.srt", "*.vtt"):
        files = sorted(output_dir.glob(pattern))
        if files:
            segments = parse_subtitle_file(files[0])
            return info, (segments or None)
    return info, None
