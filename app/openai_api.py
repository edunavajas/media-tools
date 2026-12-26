"""OpenAI-compatible transcription API, with the service's own bearer token."""
import io
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Iterator

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from app import config, whisper_pipeline, workers
from app.auth import require_token, token_problem

MODEL_ID = "whisper"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
# The multipart envelope and the other fields ride on top of the file.
MAX_BODY_BYTES = MAX_UPLOAD_BYTES + 1024 * 1024
UPLOAD_PATH = "/v1/audio/transcriptions"
# Callers give up after five minutes: two providers have to fit inside that.
PROVIDER_TIMEOUT_SECONDS = 140
# Up to here Starlette keeps the upload in memory instead of on disk.
MEMORY_UPLOAD_BYTES = 1024 * 1024

router = APIRouter(prefix="/v1", dependencies=[Depends(require_token)])


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message}}, status_code=status)


class UploadGuard:
    """ASGI middleware for the upload route.

    FastAPI reads the whole multipart body before it runs the token dependency,
    so both the token and the size are checked here, before and while reading.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope["path"] != UPLOAD_PATH:
            return await self.app(scope, receive, send)

        headers = dict(scope["headers"])
        scheme, _, token = headers.get(b"authorization", b"").decode("latin-1").partition(" ")
        problem = token_problem(token if scheme.lower() == "bearer" else None)
        if problem:
            return await JSONResponse({"detail": problem[1]}, status_code=problem[0])(scope, receive, send)
        declared = headers.get(b"content-length", b"")
        if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            return await _error(413, "file too large")(scope, receive, send)

        received = 0
        too_large = False

        async def limited_receive():
            nonlocal received, too_large
            if too_large:
                return {"type": "http.disconnect"}
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_BODY_BYTES:
                too_large = True
                return {"type": "http.disconnect"}
            return message

        async def guarded_send(message) -> None:
            # Whatever the app says about the truncated body is replaced below.
            if not too_large:
                await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except Exception:
            if not too_large:
                raise
        if too_large:
            await _error(413, "file too large")(scope, receive, send)


@router.get("/models")
def list_models() -> dict:
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}


@contextmanager
def _upload_audio(file: UploadFile) -> Iterator[Path | whisper_pipeline.UploadedAudio]:
    """The upload under a safe name; copied to a path only when ffmpeg needs one."""
    suffix = Path(file.filename or "").suffix[:8] or ".mp3"
    name = f"audio{suffix if suffix[1:].isalnum() else '.mp3'}"
    if file.size is not None and file.size <= whisper_pipeline.AUDIO_API_SIZE_THRESHOLD:
        source = file.file
        if file.size <= MEMORY_UPLOAD_BYTES:
            # httpx asks a file for its descriptor to learn the length, and that
            # alone would make the spooled file write itself to disk.
            source = io.BytesIO(source.read())
        yield whisper_pipeline.UploadedAudio(name, source)
        return
    scratch = config.data_dir()
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="openai-", dir=scratch) as directory:
        audio = Path(directory) / name
        with audio.open("wb") as target:
            shutil.copyfileobj(file.file, target)
        yield audio


# A plain ``def``: FastAPI runs it in its thread pool, so the loop stays free.
@router.post("/audio/transcriptions")
def create_transcription(
    file: UploadFile = File(...),
    model: str = Form(MODEL_ID),  # accepted for compatibility; the provider picks its own
    language: str = Form(""),
    prompt: str = Form(""),
    response_format: str = Form("json"),
    timestamp_granularities: list[str] = Form(default=[]),
    timestamp_granularities_brackets: list[str] = Form(
        default=[], alias="timestamp_granularities[]"
    ),
):
    if response_format not in ("json", "text", "verbose_json"):
        return _error(400, "response_format must be json, text or verbose_json")
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        return _error(413, "file too large")

    settings = workers._transcription_config(language)
    settings = replace(
        settings,
        timeout=min(settings.timeout, PROVIDER_TIMEOUT_SECONDS),
        max_retries=0,
    )
    granularities = tuple(timestamp_granularities_brackets or timestamp_granularities)
    with _upload_audio(file) as audio:
        try:
            result = whisper_pipeline.transcribe_with_fallback(
                audio, settings, prompt or None, granularities
            )
        except whisper_pipeline.TranscriptionError as error:
            if error.status is None:
                return _error(503, str(error))
            client_fault = error.status < 500 and error.status not in whisper_pipeline._FALLBACK_STATUSES
            return _error(error.status if client_fault else 502, str(error))

    if response_format == "verbose_json":
        return result
    if response_format == "text":
        return PlainTextResponse(result.get("text", ""))
    return {"text": result.get("text", "")}
