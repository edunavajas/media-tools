"""OpenAI-compatible transcription API, with the service's own bearer token."""
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from app import config, whisper_pipeline, workers
from app.auth import require_token

MODEL_ID = "whisper"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
# Callers give up after five minutes: two providers have to fit inside that.
PROVIDER_TIMEOUT_SECONDS = 140

router = APIRouter(prefix="/v1", dependencies=[Depends(require_token)])


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message}}, status_code=status)


@router.get("/models")
def list_models() -> dict:
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}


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
    suffix = Path(file.filename or "").suffix[:8] or ".mp3"
    scratch = config.data_dir()
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="openai-", dir=scratch) as directory:
        audio = Path(directory) / f"audio{suffix if suffix[1:].isalnum() else '.mp3'}"
        with audio.open("wb") as target:
            shutil.copyfileobj(file.file, target)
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
