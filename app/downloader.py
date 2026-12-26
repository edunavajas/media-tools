"""Video download via the yt_dlp Python API, plus the supported-sites list."""
import logging
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

import yt_dlp

from app import config

logger = logging.getLogger(__name__)

# ext=mp4 does not filter codecs: YouTube serves AV1 inside MP4, which Premiere
# Pro cannot decode. Pin H.264/AAC; H.264 tops out at 1080p so 4K now yields
# 1080p, and a video with no H.264 format fails instead of silently giving AV1.
# Extractors label H.264 inconsistently (YouTube: "avc1", TikTok: "h264"), so
# both tags must be tried before giving up — commit 983400b broke TikTok by
# matching "avc1" only (prod: "Requested format is not available").
DOWNLOAD_FORMAT = (
    "bv*[vcodec^=avc1]+ba[acodec^=mp4a]"
    "/bv*[vcodec^=h264]+ba[acodec^=aac]"
    "/b[vcodec^=avc1]"
    "/b[vcodec^=h264]"
)
# Last-resort selector used only when the pinned branches match nothing: some
# extractors report vcodec=None for H.264 streams, which the labels above
# cannot see. _ensure_h264_video then transcodes anything that is not really
# H.264, so this never delivers AV1/VP9 to Premiere.
FALLBACK_FORMAT = "bv*+ba/b"
FORMAT_UNAVAILABLE_MARKER = "Requested format is not available"

SUPPORTED_SITES: list[dict[str, Any]] = [
    {"name": "YouTube", "domains": ["youtube.com", "youtu.be"]},
    {"name": "TikTok", "domains": ["tiktok.com"]},
    {"name": "Instagram", "domains": ["instagram.com"]},
    {"name": "X / Twitter", "domains": ["x.com", "twitter.com"]},
    {"name": "Facebook", "domains": ["facebook.com", "fb.watch"]},
    {"name": "LinkedIn", "domains": ["linkedin.com"]},
    {"name": "Twitch", "domains": ["twitch.tv"]},
    {"name": "Reddit", "domains": ["reddit.com"]},
    {"name": "Vimeo", "domains": ["vimeo.com"]},
    {"name": "Dailymotion", "domains": ["dailymotion.com", "dai.ly"]},
]

SUPPORTED_SITES_NOTE = (
    "yt-dlp soporta ~1000+ sitios; esta es una lista curada de los más "
    "habituales. Cualquier URL soportada por yt-dlp debería funcionar."
)


def extract_metadata(info: dict[str, Any]) -> dict[str, Any]:
    """Pull the curated metadata subset out of a yt-dlp info dict."""
    return {
        "title": info.get("title"),
        "extractor": info.get("extractor"),
        "duration": info.get("duration"),
        "filesize": info.get("filesize") or info.get("filesize_approx"),
        "thumbnail": info.get("thumbnail"),
    }


def _hhmmss_tag(seconds: Optional[float]) -> str:
    """Render seconds as zero-padded HH-MM-SS; None (open end) as END."""
    if seconds is None:
        return "END"
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}-{minutes:02d}-{secs:02d}"


def _download_ranges(
    start_seconds: Optional[float], end_seconds: Optional[float]
) -> Callable[[dict[str, Any], Any], list[dict[str, Any]]]:
    """Build the yt-dlp download_ranges callable for a time fragment.

    A fragment that covers the whole video is NOT a trim: returning the bare
    ``{}`` marker makes yt-dlp skip its ffmpeg section/merge path and stream the
    file as-is (see YoutubeDL.process_info), avoiding a full re-encode. Clients
    commonly send ``start=0, end=duration`` from a "full video" default, and
    treating that as a trim used to re-encode hours of video.
    """

    def _ranges(
        info_dict: dict[str, Any], ydl: Any
    ) -> list[dict[str, Any]]:
        start = float(start_seconds or 0.0)
        end = float("inf") if end_seconds is None else float(end_seconds)
        duration = info_dict.get("duration")
        covers_whole_video = start <= 0 and (
            end == float("inf")
            or (isinstance(duration, (int, float)) and end >= duration - 0.5)
        )
        if covers_whole_video:
            return [{}]
        return [{"start_time": start, "end_time": end}]

    return _ranges


def _video_codec(path: Path) -> str:
    """Return the codec name ffprobe reports for the first video stream."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"could not validate downloaded file {path}: ffprobe exited "
            f"{result.returncode}: {result.stderr.strip()}"
        )
    return result.stdout.strip().split(",")[0]


def _transcode_to_h264(path: Path, *, copy_video: bool = False) -> Path:
    """Produce a validated MP4, preserving an existing H.264 video stream."""
    target = path.with_suffix(".mp4")
    # A merge may have left another MP4 with this basename in the job directory.
    index = 0
    while target != path and target.exists():
        index += 1
        target = path.with_name(f"{path.stem}.converted-{index}.mp4")
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        tmp = Path(work) / "output.mp4"
        try:
            result = _run_ffmpeg(path, tmp, copy_video=copy_video)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"could not transcode {path} to h264: ffmpeg timed out after "
                f"{config.transcode_timeout_seconds()}s"
            ) from exc
        if result.returncode != 0:
            raise RuntimeError(
                f"could not transcode {path} to h264: ffmpeg exited "
                f"{result.returncode}: {result.stderr.strip()[-300:]}"
            )
        codec = _video_codec(tmp)
        if codec != "h264":
            raise RuntimeError(
                f"unsupported video codec {codec!r}: expected h264 "
                "(Premiere Pro cannot decode AV1/VP9)"
            )
        tmp.replace(target)
    return target


def _run_ffmpeg(
    path: Path, tmp: Path, *, copy_video: bool
) -> "subprocess.CompletedProcess[str]":
    video = ["-c:v", "copy"] if copy_video else [
        "-c:v", "libx264", "-preset", config.transcode_preset(), "-crf", "21",
        "-threads", "0", "-pix_fmt", "yuv420p",
    ]
    return subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(path),
            "-map", "0:v:0", "-map", "0:a:0?",
            *video,
            "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart",
            str(tmp),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=config.transcode_timeout_seconds(),
    )


def _ensure_h264_video(path: Path) -> Path:
    """Guarantee the delivered file is H.264 (the Premiere Pro contract).

    Exit code alone is useless (a valid AV1 file exits 0) and a corrupt file
    exits 1 with empty stdout, so ffprobe is checked. Sources that only offer
    VP9/AV1 (Instagram DASH, X, Reddit...) are transcoded instead of rejected:
    prod 2026-11-27 failed every Instagram post with "unsupported video codec
    'vp9'".
    """
    codec = _video_codec(path)
    if codec == "h264" and path.suffix == ".mp4":
        return path
    logger.info("Preparing MP4 for %s (video codec %s)", path.name, codec)
    return _transcode_to_h264(path, copy_video=codec == "h264")


VIMEO_ID_RE = re.compile(
    r"^https?://(?:www\.)?vimeo\.com/(?:[a-z]+/[^/]+/|(?:channels|groups)/[^/]+/videos/)?"
    r"(?P<id>\d+)(?:/(?P<hash>[0-9a-f]{8,}))?/?(?:[?#].*)?$"
)
VIMEO_LOGIN_MARKER = "The web client only works when logged-in"


def _vimeo_player_url(url: str) -> Optional[str]:
    """Embed-player URL for a vimeo.com page URL.

    yt-dlp's vimeo web client demands a login for anonymous page URLs, but the
    player endpoint works without one for embeddable videos.
    """
    m = VIMEO_ID_RE.match(url)
    if not m:
        return None
    player = f"https://player.vimeo.com/video/{m.group('id')}"
    if m.group("hash"):
        player += f"?h={m.group('hash')}"
    return player


def _extract_with_fallbacks(
    url: str, ydl_opts: dict[str, Any]
) -> dict[str, Any]:
    """Run yt-dlp, retrying the known recoverable failure classes."""
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            return ydl.extract_info(url, download=True)
    except yt_dlp.utils.DownloadError as e:
        err = e
    msg = str(err)

    player = _vimeo_player_url(url)
    if VIMEO_LOGIN_MARKER in msg and player:
        logger.warning(f"vimeo page needs login for {url}; using player URL")
        return _extract_with_fallbacks(player, ydl_opts)

    if FORMAT_UNAVAILABLE_MARKER not in msg:
        raise RuntimeError(f"yt-dlp download failed: {err}") from err

    # The pinned codec branches matched no format. Retry codec-agnostic once:
    # either the stream really lacks H.264 (the transcode step then fixes it)
    # or the extractor mislabeled the codecs and this recovers the download.
    logger.warning(
        f"pinned H.264 format unavailable for {url}; "
        "retrying with best available codec"
    )
    retry_opts = {**ydl_opts, "format": FALLBACK_FORMAT}
    try:
        with yt_dlp.YoutubeDL(retry_opts) as ydl:
            return ydl.extract_info(url, download=True)
    except yt_dlp.utils.DownloadError as retry_exc:
        err = retry_exc

    # Stale/anonymous cookies make YouTube serve only storyboards ("Requested
    # format is not available" even for the permissive selector): last try
    # without the cookie jar.
    if FORMAT_UNAVAILABLE_MARKER in str(err) and retry_opts.get("cookiefile"):
        logger.warning(f"still no formats for {url}; retrying without cookies")
        nocookie = {k: v for k, v in retry_opts.items() if k != "cookiefile"}
        try:
            with yt_dlp.YoutubeDL(nocookie) as ydl:
                return ydl.extract_info(url, download=True)
        except yt_dlp.utils.DownloadError as last_exc:
            err = last_exc
    raise RuntimeError(f"yt-dlp download failed: {err}") from err


def download_video(
    url: str,
    output_dir: Path,
    progress_hook: Optional[Callable[[dict[str, Any]], None]] = None,
    hook_throttle_seconds: float = 1.0,
    start_seconds: Optional[float] = None,
    end_seconds: Optional[float] = None,
) -> tuple[Path, dict[str, Any]]:
    """
    Download a video as mp4 into output_dir.

    Args:
        url: Video URL (any yt-dlp supported site)
        output_dir: Directory for the output file
        progress_hook: Called with throttled progress dicts:
            {percent, downloaded_bytes, total_bytes, speed, eta, filename}
        hook_throttle_seconds: Minimum interval between "downloading" updates
        start_seconds: Optional fragment start (seconds, inclusive)
        end_seconds: Optional fragment end (seconds, exclusive)

    Returns:
        (final mp4 path, metadata dict)

    Raises:
        RuntimeError: if yt-dlp fails or no mp4 is produced.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    last_emit = 0.0

    def _hook(d: dict[str, Any]) -> None:
        nonlocal last_emit
        if progress_hook is None:
            return
        status = d.get("status")
        if status == "downloading":
            now = time.monotonic()
            if now - last_emit < hook_throttle_seconds:
                return
            last_emit = now
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            downloaded = d.get("downloaded_bytes", 0)
            percent = (downloaded / total * 100.0) if total else None
            progress_hook({
                "status": "downloading",
                "percent": percent,
                "downloaded_bytes": downloaded,
                "total_bytes": total,
                "speed": d.get("speed"),
                "eta": d.get("eta"),
                "filename": d.get("filename"),
            })
        elif status == "finished":
            progress_hook({
                "status": "finished",
                "percent": 100.0,
                "downloaded_bytes": d.get("downloaded_bytes")
                or d.get("total_bytes"),
                "total_bytes": d.get("total_bytes"),
                "speed": None,
                "eta": 0,
                "filename": d.get("filename"),
            })

    has_range = start_seconds is not None or end_seconds is not None
    if has_range:
        trim_tag = (
            f" [trim-{_hhmmss_tag(start_seconds)}-{_hhmmss_tag(end_seconds)}]"
        )
        outtmpl = str(
            output_dir / f"%(title).80s [%(id)s]{trim_tag}.%(ext)s"
        )
    else:
        outtmpl = str(output_dir / "%(title).80s [%(id)s].%(ext)s")

    ydl_opts: dict[str, Any] = {
        "format": DOWNLOAD_FORMAT,
        "merge_output_format": "mp4",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "no_warnings": True,
        "progress_hooks": [_hook],
    }
    if has_range:
        ydl_opts["download_ranges"] = _download_ranges(
            start_seconds, end_seconds
        )
    ydl_opts.update(config.ytdlp_options(url))

    info = _extract_with_fallbacks(url, ydl_opts)

    if info is None:
        raise RuntimeError("yt-dlp returned no info for the URL")

    metadata = extract_metadata(info)

    # Resolve the final file path: requested_downloads carries the
    # post-processed filepath in recent yt-dlp versions; fall back to glob.
    final_path: Optional[Path] = None
    requested = info.get("requested_downloads") or []
    if requested and requested[0].get("filepath"):
        candidate = Path(requested[0]["filepath"])
        if candidate.exists():
            final_path = candidate
    if final_path is None:
        mp4s = sorted(output_dir.glob("*.mp4"))
        if mp4s:
            final_path = mp4s[0]
    if final_path is None:
        raise RuntimeError("download finished but no mp4 file was produced")

    # Covers the full download and the trim path alike: download_ranges
    # stream-copies, so a wrong-codec source survives the trim untouched.
    final_path = _ensure_h264_video(final_path)

    # The source size can change when trimming, remuxing or transcoding.
    metadata["filesize"] = final_path.stat().st_size

    logger.info(f"Downloaded {url} -> {final_path}")
    return final_path, metadata


def probe_video(url: str) -> dict[str, Any]:
    """
    Extract metadata for a URL without downloading it.

    Raises:
        RuntimeError: if yt-dlp fails or returns no info.
    """
    ydl_opts: dict[str, Any] = {
        "skip_download": True,
        "noplaylist": True,
        "no_warnings": True,
    }
    ydl_opts.update(config.ytdlp_options(url))

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as e:
        player = _vimeo_player_url(url)
        if VIMEO_LOGIN_MARKER not in str(e) or not player:
            raise RuntimeError(f"yt-dlp probe failed: {e}") from e
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(player, download=False)
        except yt_dlp.utils.DownloadError as e2:
            raise RuntimeError(f"yt-dlp probe failed: {e2}") from e2

    if info is None:
        raise RuntimeError("yt-dlp returned no info for the URL")

    duration = info.get("duration")
    return {
        "url": url,
        "title": info.get("title"),
        "duration": float(duration) if duration is not None else None,
        "extractor": info.get("extractor"),
        "thumbnail": info.get("thumbnail"),
        "is_live": bool(info.get("is_live")),
    }
