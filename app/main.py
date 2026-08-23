"""
FastAPI backend for the Secure Ultrasound Image Watermarking system.

Run locally with:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

Then point your Flutter app at:
    http://<your-computer-ip>:8000

Endpoints:
    POST /login                       -> {"success": bool}
    POST /process                     -> multipart upload (owner, file) -> job result
    GET  /jobs/{job_id}               -> job result JSON (re-fetch after processing)
    GET  /files/{job_id}/{filename}   -> download any generated file (image / PDF / etc.)
"""

import os
import shutil
import uuid

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app import core

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_ROOT = os.path.join(BASE_DIR, "outputs")
UPLOAD_ROOT = os.path.join(BASE_DIR, "uploads")
os.makedirs(OUTPUT_ROOT, exist_ok=True)
os.makedirs(UPLOAD_ROOT, exist_ok=True)

USER_DB = core.create_user_database(BASE_DIR)

app = FastAPI(title="Ultrasound Watermarking API")

# Allow the mobile app (and local testing tools) to call this freely.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job store. Swap for a real DB/queue if you need this to survive restarts
# or handle heavy concurrent load.
JOBS: dict[str, dict] = {}


class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    success: bool


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/login", response_model=LoginResponse)
def login(payload: LoginRequest):
    success = core.verify_login(USER_DB, payload.username, payload.password)
    return {"success": success}


def _public_job_view(job_id: str, result: dict) -> dict:
    """Convert internal file paths into API download URLs the app can hit."""
    def url(path):
        return f"/files/{job_id}/{os.path.basename(path)}" if path else None

    return {
        "job_id": job_id,
        "owner": result["owner"],
        "watermark_verified": result["watermark_verified"],
        "tamper_status": result["tamper_status"],
        "image_hash": result["image_hash"],
        "metrics": result["metrics"],
        "statistics": result["statistics"],
        "robustness": result["robustness"],
        "execution_seconds": result["execution_seconds"],
        "pdf_password": result["pdf_password"],
        "files": {
            "watermarked_image": url(result["watermarked_image"]),
            "pdf_report": url(result["pdf_report"]),
            "qr_code": url(result["qr_code"]),
            "dashboard": url(result["dashboard"]),
        },
    }


@app.post("/process")
async def process_image(owner: str = Form(...), file: UploadFile = File(...)):
    job_id = uuid.uuid4().hex[:12]
    job_upload_dir = os.path.join(UPLOAD_ROOT, job_id)
    job_output_dir = os.path.join(OUTPUT_ROOT, job_id)
    os.makedirs(job_upload_dir, exist_ok=True)

    ext = os.path.splitext(file.filename or "")[1] or ".png"
    saved_path = os.path.join(job_upload_dir, f"input{ext}")
    with open(saved_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = core.run_pipeline(owner, saved_path, job_output_dir)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    JOBS[job_id] = result
    return _public_job_view(job_id, result)


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    result = JOBS.get(job_id)
    if not result:
        raise HTTPException(status_code=404, detail="Job not found")
    return _public_job_view(job_id, result)


@app.get("/files/{job_id}/{filename}")
def get_file(job_id: str, filename: str):
    path = os.path.join(OUTPUT_ROOT, job_id, filename)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path)
