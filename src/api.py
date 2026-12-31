"""FastAPI entry point for NeuroSeg inference."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

import torch
from fastapi import FastAPI, HTTPException, Request, Response
from python_multipart.exceptions import MultipartParseError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect

from .inference import InputTooLarge, InvalidInput, Predictor

MAX_BODY_BYTES = 32 * 1024**2
LOGGER = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    backend = os.getenv("NEUROSEG_BACKEND", "segresnet")
    default_artifact = {
        "segresnet": "runs/hw3_smoke/segresnet_epoch_001.pt",
        "threshold": "reports/hw3_smoke/baseline_metrics.json",
    }
    app.state.predictor = None
    app.state.in_flight = 0
    app.state.worker = asyncio.Lock()
    app.state.capacity = int(os.getenv("NEUROSEG_MAX_IN_FLIGHT", "4"))
    if app.state.capacity < 1:
        raise ValueError("NEUROSEG_MAX_IN_FLIGHT must be positive")
    try:
        torch.set_num_threads(int(os.getenv("NEUROSEG_TORCH_THREADS", "2")))
        artifact = Path(os.getenv("NEUROSEG_ARTIFACT", default_artifact.get(backend, "")))
        app.state.predictor = Predictor(backend, artifact, os.getenv("NEUROSEG_DEVICE", "cpu"))
        LOGGER.info("model_ready backend=%s device=%s", backend, app.state.predictor.device)
    except Exception:
        LOGGER.exception("model_load_failed")
    yield
    app.state.predictor = None


app = FastAPI(title="NeuroSeg Core", lifespan=lifespan)


def fail(status: int, code: str, message: str, *, retry: bool = False):
    LOGGER.warning("predict_rejected status=%d code=%s", status, code)
    raise HTTPException(
        status,
        detail={"code": code, "message": message},
        headers={"Retry-After": "1"} if retry else None,
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/ready")
async def ready(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(503, detail={"code": "MODEL_NOT_READY"})
    return {"status": "ready", "backend": predictor.backend, "device": str(predictor.device)}


def run_prediction(predictor: Predictor, flair: UploadFile, t1ce: UploadFile):
    cuda = predictor.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(predictor.device)
    mask = predictor.predict(flair.file, t1ce.file)
    peak = torch.cuda.max_memory_allocated(predictor.device) if cuda else None
    return mask, peak


@app.post(
    "/predict",
    response_class=Response,
    responses={200: {"content": {"application/gzip": {}}}},
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["flair", "t1ce"],
                        "properties": {
                            name: {"type": "string", "format": "binary"}
                            for name in ("flair", "t1ce")
                        },
                    }
                }
            },
        }
    },
)
async def predict(request: Request):
    state = request.app.state
    predictor = getattr(state, "predictor", None)
    if predictor is None:
        fail(503, "MODEL_NOT_READY", "Model is unavailable", retry=True)

    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type != "multipart/form-data":
        fail(415, "INVALID_CONTENT_TYPE", "Expected multipart/form-data")
    length = request.headers.get("content-length", "")
    if request.headers.get("transfer-encoding") or not length.isascii() or not length.isdecimal():
        fail(411, "LENGTH_REQUIRED", "Send the request with Content-Length")
    if len(length) > 10 or int(length) > MAX_BODY_BYTES:
        fail(413, "INPUT_TOO_LARGE", "Request body exceeds 32 MiB")
    if state.in_flight >= state.capacity:
        fail(429, "BUSY", "Inference capacity is full", retry=True)

    started = perf_counter()
    state.in_flight += 1
    try:
        async with state.worker:
            async with request.form(max_files=2, max_fields=0) as form:
                flair, t1ce = form.get("flair"), form.get("t1ce")
                if not isinstance(flair, UploadFile) or not isinstance(t1ce, UploadFile):
                    fail(422, "INVALID_PARTS", "Expected files flair and t1ce")
                mask, peak = await run_in_threadpool(run_prediction, predictor, flair, t1ce)
    except HTTPException:
        raise
    except (StarletteHTTPException, ClientDisconnect, MultipartParseError):
        fail(400, "INVALID_MULTIPART", "Could not read the multipart body")
    except InputTooLarge as error:
        fail(413, "INPUT_TOO_LARGE", str(error))
    except InvalidInput as error:
        fail(422, "INVALID_VOLUME", str(error))
    except (MemoryError, torch.OutOfMemoryError):
        fail(503, "OUT_OF_MEMORY", "Insufficient inference memory", retry=True)
    except Exception as error:
        if isinstance(error, RuntimeError) and "DefaultCPUAllocator" in str(error):
            fail(503, "OUT_OF_MEMORY", "Insufficient shared memory", retry=True)
        LOGGER.error("predict_failed type=%s", type(error).__name__)
        raise HTTPException(500, detail={"code": "INFERENCE_FAILED"}) from None
    finally:
        state.in_flight -= 1

    LOGGER.info(
        "predict_completed backend=%s elapsed_ms=%.1f cuda_peak_bytes=%s",
        predictor.backend,
        (perf_counter() - started) * 1000,
        peak,
    )
    headers = {"Content-Disposition": 'attachment; filename="mask.nii.gz"'}
    if peak is not None:
        headers["X-CUDA-Peak-Allocated-Bytes"] = str(peak)
    return Response(mask, media_type="application/gzip", headers=headers)
