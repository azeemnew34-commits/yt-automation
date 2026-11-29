"""YT Automation — Try Now.

A visitor pastes an idea, picks a style and aspect ratio, clicks Try Now and
watches a REAL 30-second video being generated stage by stage. There is no
simulation anywhere: the status endpoint reports the pipeline's actual state.

Run:
    export GEMINI_API_KEY=...        # never hardcode the key
    uvicorn main:app --host 0.0.0.0 --port 8000
"""

import json
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

import pipeline

BASE_DIR = Path(__file__).resolve().parent
JOBS_DIR = BASE_DIR / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
_idx = BASE_DIR / "static" / "index.html"
if not _idx.exists():
    _idx = BASE_DIR / "index.html"
INDEX_HTML = _idx.read_text(encoding="utf-8")

app = FastAPI(title="YT Automation — Try Now")


class Job:
    def __init__(self, job_id: str):
        self.id = job_id
        self.dir = JOBS_DIR / job_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.stage_index = 0
        self.percent = 0
        self.state = "queued"  # queued | running | complete | error
        self.error: str | None = None
        self.title = ""
        self._lock = threading.Lock()

    def update(self, stage_index: int, percent: int) -> None:
        with self._lock:
            self.stage_index = stage_index
            self.percent = max(self.percent, min(percent, 100))
            self.state = "running"

    def status(self) -> dict:
        with self._lock:
            return {
                "job_id": self.id,
                "stage_index": self.stage_index,
                "stage_name": pipeline.STAGES[self.stage_index],
                "stages": pipeline.STAGES,
                "percent": self.percent,
                "state": self.state,
                "error": self.error,
                "title": self.title,
            }


JOBS: dict[str, Job] = {}


def _run_job(job: Job, idea: str, style: str, ratio: str) -> None:
    try:
        pipeline.run_pipeline(job, idea, style, ratio)
        with job._lock:
            job.state = "complete"
            job.percent = 100
    except Exception as exc:  # surfaced honestly to the visitor
        with job._lock:
            job.state = "error"
            job.error = str(exc)


class GenerateRequest(BaseModel):
    idea: str
    style: str
    ratio: str


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_HTML


@app.post("/api/generate")
def generate(req: GenerateRequest) -> dict:
    idea = req.idea.strip()
    if not idea:
        raise HTTPException(status_code=422, detail="Please paste an idea first.")
    if req.style not in pipeline.STYLE_PROMPTS:
        raise HTTPException(status_code=422, detail=f"Unknown style: {req.style}")
    try:
        from render import normalize_ratio
        ratio = normalize_ratio(req.ratio)
    except ValueError:
        raise HTTPException(status_code=422, detail=f"Unknown ratio: {req.ratio}")

    job = Job(uuid.uuid4().hex[:12])
    JOBS[job.id] = job
    thread = threading.Thread(
        target=_run_job, args=(job, idea, req.style, ratio), daemon=True
    )
    thread.start()
    return {"job_id": job.id}


@app.get("/api/status/{job_id}")
def status(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job.status()


@app.get("/api/video/{job_id}")
def video(job_id: str) -> FileResponse:
    job = JOBS.get(job_id)
    path = (JOBS_DIR / job_id / "video.mp4")
    if job is None or not path.exists():
        raise HTTPException(status_code=404, detail="Video not ready.")
    meta_path = JOBS_DIR / job_id / "meta.json"
    filename = "yt-automation-demo.mp4"
    if meta_path.exists():
        try:
            title = json.loads(meta_path.read_text(encoding="utf-8")).get("title")
            if title:
                filename = "".join(
                    c if c.isalnum() or c in " -_" else "" for c in title
                ).strip().replace(" ", "-") + ".mp4"
        except (json.JSONDecodeError, OSError):
            pass
    return FileResponse(path, media_type="video/mp4", filename=filename)
