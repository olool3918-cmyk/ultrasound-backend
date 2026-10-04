"""
FastAPI backend for the Secure Ultrasound Image Watermarking system.

Run locally with:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

Then point your Flutter app at:
    http://<your-computer-ip>:8000

Endpoints:
    POST /register                    -> {"success": bool} (False if username taken)
    POST /login                       -> {"success": bool}
    POST /process                     -> multipart upload (owner, username, password, file, detailed) -> job result
    GET  /jobs/{job_id}               -> job result JSON (re-fetch after processing)
    GET  /files/{job_id}/{filename}   -> download any generated file (image / PDF / etc.)

Security note: there is no longer a single global watermark/PDF password.
Every user's own login password is what locks their watermark and PDF
report, so /process now requires username + password on every call (not
just at login) -- the password is verified here, used in-memory to run the
pipeline, and never stored. See core.py's module docstring for the full
reasoning.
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


class RegisterRequest(BaseModel):
    username: str
    password: str


class RegisterResponse(BaseModel):
    success: bool
    message: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/register", response_model=RegisterResponse)
def register(payload: RegisterRequest):
    if not payload.username.strip() or not payload.password:
        raise HTTPException(status_code=400, detail="Username and password are required.")
    if len(payload.password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters.")

    created = core.register_user(USER_DB, payload.username.strip(), payload.password)
    if not created:
        return {"success": False, "message": "That username is already taken."}
    return {"success": True, "message": "Account created."}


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
        "statistics": result.get("statistics"),
        "robustness": result.get("robustness"),
        "warnings": result.get("warnings", []),
        "execution_seconds": result["execution_seconds"],
        # This is just handing the user back the password they themselves
        # typed in -- not a new disclosure, since nothing else knows it.
        "pdf_password": result.get("pdf_password"),
        "files": {
            "watermarked_image": url(result["watermarked_image"]),
            "pdf_report": url(result.get("pdf_report")),
            "qr_code": url(result.get("qr_code")),
            "dashboard": url(result.get("dashboard")),
        },
    }


@app.post("/process")
async def process_image(
    owner: str = Form(...),
    username: str = Form(...),
    password: str = Form(...),
    file: UploadFile = File(...),
    detailed: bool = Form(False),
):
    # Every processing request re-authenticates. This is what makes it safe
    # for the pipeline to use `password` as the watermark/PDF secret: we've
    # just confirmed it's genuinely this user's password, not something a
    # caller is allowed to pick arbitrarily.
    if not core.verify_login(USER_DB, username, password):
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    job_id = uuid.uuid4().hex[:12]
    job_upload_dir = os.path.join(UPLOAD_ROOT, job_id)
    job_output_dir = os.path.join(OUTPUT_ROOT, job_id)
    os.makedirs(job_upload_dir, exist_ok=True)

    ext = os.path.splitext(file.filename or "")[1] or ".png"
    saved_path = os.path.join(job_upload_dir, f"input{ext}")
    with open(saved_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = core.run_pipeline(
            owner, saved_path, job_output_dir, password=password, detailed=detailed
        )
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