"""HTTP surface for the planner. The browser sends a question; the ledger stays on the session."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from neuroroute import ledger
from neuroroute.loop import PATHS, run_query
from neuroroute.pricing import card
from neuroroute.runtime import STUDY_PATH

STATIC = Path(__file__).resolve().parent / "static"
ASSETS = Path(__file__).resolve().parent / "assets"
COOKIE = "nr_session"
MAX_QUERY = 2000
MAX_IMAGE = 1_500_000
MAX_AUDIO = 2_000_000

app = FastAPI(
    title="NeuroRoute",
    telemetry={"tracing": False, "metrics": False, "logs": False, "operation_spans": False},
)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")

_HITS: dict[str, list[float]] = {}


def _session(request: Request, response: Response) -> str:
    current = request.cookies.get(COOKIE, "")
    if len(current) < 16:
        current = uuid.uuid4().hex
    response.set_cookie(COOKIE, current, httponly=True, samesite="lax", max_age=60 * 60 * 24 * 30)
    return current


def _limit(session_id: str) -> None:
    now = time.monotonic()
    if len(_HITS) > 400:
        stale = [key for key, stamps in _HITS.items() if not stamps or now - stamps[-1] >= 60]
        for key in stale:
            _HITS.pop(key, None)
        if len(_HITS) > 400:
            _HITS.clear()
    hits = [stamp for stamp in _HITS.get(session_id, []) if now - stamp < 60]
    if len(hits) >= 40:
        raise HTTPException(status_code=429, detail="Too many routes in the last minute.")
    hits.append(now)
    _HITS[session_id] = hits


@app.middleware("http")
async def _errors(request: Request, call_next):
    try:
        return await call_next(request)
    except HTTPException:
        raise
    except Exception:
        return JSONResponse({"error": "The route failed."}, status_code=500)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict:
    backend = os.environ.get("NEUROROUTE_BACKEND", "sim").lower()
    models = {name: spec["model"] for name, spec in card()["nodes"].items()}
    if backend == "live":
        from neuroroute.live import model_for, openrouter_on

        if openrouter_on():
            models = {**models, **{t: model_for(t) for t in ("small", "medium", "large", "verifier")}}
            detail = (
                "Live models through OpenRouter. Small, medium, large, and the verifier are four different "
                "open-weights families, and each call's latency, tokens, and cost are measured. "
                "Retrieval, the code tool, vision, and speech run locally."
            )
        else:
            detail = (
                "Live mode is on. Small, medium, and the verifier use the configured Ollama host. "
                "The large tier uses the configured OpenAI-compatible host when a key is set, and the rehearsal otherwise."
            )
    else:
        detail = (
            "Simulated tiers. No model host is called. "
            "The study is a rehearsal with a fixed capability gap, not a result about a frontier model."
        )
    return {"backend": backend, "detail": detail, "models": models}


LIVE_EVAL_PATH = STUDY_PATH.parent / "live_eval.json"


@app.get("/api/live-eval")
def live_eval() -> JSONResponse:
    if not LIVE_EVAL_PATH.exists():
        return JSONResponse({"available": False})
    payload = json.loads(LIVE_EVAL_PATH.read_text())
    return JSONResponse({"available": True, "models": payload["models"], "summary": payload["summary"], "elapsed_s": payload["elapsed_s"]})


@app.get("/api/study")
def study() -> JSONResponse:
    if not STUDY_PATH.exists():
        raise HTTPException(status_code=503, detail="The study has not been built.")
    return JSONResponse(json.loads(STUDY_PATH.read_text()))


@app.get("/api/traces")
def traces(request: Request, response: Response) -> dict:
    session_id = _session(request, response)
    return {"traces": ledger.list_session(session_id)}


@app.get("/api/traces/{trace_id}")
def trace_detail(trace_id: str, request: Request, response: Response) -> dict:
    session_id = _session(request, response)
    if not trace_id.replace("-", "").isalnum():
        raise HTTPException(status_code=400, detail="Unknown trace.")
    found = ledger.get_owned(session_id, trace_id)
    if found is None:
        raise HTTPException(status_code=404, detail="That trace is not in this session.")
    return found


@app.post("/api/route")
async def route(
    request: Request,
    response: Response,
    query: str = Form(""),
    risk: str = Form(""),
    pin_first: str = Form(""),
    image: UploadFile | None = File(None),
    audio: UploadFile | None = File(None),
) -> dict:
    session_id = _session(request, response)
    _limit(session_id)
    text = (query or "").strip()
    if len(text) > MAX_QUERY:
        raise HTTPException(status_code=400, detail="Keep the question under 2,000 characters.")
    image_bytes = await _read_upload(image, MAX_IMAGE, "Image")
    audio_bytes = await _read_upload(audio, MAX_AUDIO, "Audio")
    if not text and not image_bytes and not audio_bytes:
        raise HTTPException(status_code=400, detail="Ask a question or attach a plaque or a clip.")
    caller = risk if risk in {"low", "medium", "high"} else None
    pinned = pin_first if pin_first in PATHS else None
    result = run_query(text, image=image_bytes, audio=audio_bytes, risk=caller, pin_first=pinned)
    trace_id = uuid.uuid4().hex
    result["id"] = trace_id
    try:
        ledger.save(session_id, trace_id, json.dumps(result), result)
    except OSError:
        result["saved"] = False
    else:
        result["saved"] = True
    return result


async def _read_upload(upload: UploadFile | None, limit: int, label: str) -> bytes | None:
    if upload is None or not upload.filename:
        return None
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=400, detail=f"{label} is over the size limit.")
    return data


def main() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", "8742"))
    # Localhost unless asked otherwise, so a live API key is not reachable
    # from the rest of the network.
    host = os.environ.get("NEUROROUTE_HOST", "127.0.0.1")
    uvicorn.run("neuroroute.server:app", host=host, port=port)


if __name__ == "__main__":
    main()
