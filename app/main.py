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

Pages:
    GET  /patient/login               -> Patient login page
    GET  /doctor/login                -> Doctor login page
    GET  /doctor/advice               -> Doctor health advice dashboard

Security note: /login returns a role and a token. Advice and patient records
need that token. Only doctors can call /process, and each report gets its own
random PDF password, which the patient sees in their records.
"""

import os
import re
import secrets
import shutil
import sqlite3
import uuid

from fastapi import FastAPI, UploadFile, Depends, File, Form, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from app import core

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_ROOT = os.path.join(BASE_DIR, "outputs")
UPLOAD_ROOT = os.path.join(BASE_DIR, "uploads")
TEMPLATES_DIR = os.path.join(BASE_DIR, "app", "templates")
os.makedirs(OUTPUT_ROOT, exist_ok=True)
os.makedirs(UPLOAD_ROOT, exist_ok=True)

USER_DB = core.create_user_database(BASE_DIR)

TOKENS: dict[str, tuple[str, str]] = {}  # token -> (username, role)


def _sql(query, args=()):
    conn = sqlite3.connect(USER_DB)
    try:
        with conn:
            return conn.execute(query, args).fetchall()
    finally:
        conn.close()


_sql("""CREATE TABLE IF NOT EXISTS AppReports(
    job_id TEXT PRIMARY KEY, patient TEXT, doctor TEXT, datetime TEXT,
    hash TEXT, status TEXT, pdf TEXT, pdf_password TEXT)""")

# core.py creates a default doctor with a known password. Remove it.
if core.verify_doctor(USER_DB, core.DEFAULT_LOGIN_USER, core.DEFAULT_LOGIN_PASSWORD):
    _sql("DELETE FROM Doctors WHERE Username=?", (core.DEFAULT_LOGIN_USER,))


def _current(authorization: str = Header("")):
    user = TOKENS.get(authorization.removeprefix("Bearer "))
    if not user:
        raise HTTPException(status_code=401, detail="Please log in again.")
    return user


def _doctor_or_self(patient, user):
    if user[1] != "doctor" and user[0] != patient:
        raise HTTPException(status_code=403, detail="Not allowed.")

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

# Job ids are always 12 hex characters (see process_image below).
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{12}$")


class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    success: bool
    role: str | None = None
    token: str | None = None


class RegisterRequest(BaseModel):
    username: str
    password: str
    role: str = "patient"  # "patient" or "doctor"


class RegisterResponse(BaseModel):
    success: bool
    message: str


class AdviceRequest(BaseModel):
    doctor_username: str
    patient_username: str
    advice_text: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/register", response_model=RegisterResponse)
def register(payload: RegisterRequest):
    if not payload.username.strip() or not payload.password:
        raise HTTPException(status_code=400, detail="Username and password are required.")
    if len(payload.password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters.")

    role = payload.role.lower()
    name = payload.username.strip()
    if role == "doctor" and os.getenv("ALLOW_DOCTOR_SIGNUP") != "1":
        raise HTTPException(status_code=400, detail="Doctor sign-up is closed.")
    if _sql("SELECT 1 FROM Patients WHERE Username=? UNION SELECT 1 FROM Doctors WHERE Username=?",
            (name, name)):
        return {"success": False, "message": "That username is already taken."}
    if role == "doctor":
        success = core.register_doctor(USER_DB, payload.username.strip(), payload.password)
        msg = "Doctor account created."
    else:
        success = core.register_patient(USER_DB, payload.username.strip(), payload.password)
        msg = "Patient account created."

    if not success:
        return {"success": False, "message": "That username is already taken."}
    return {"success": True, "message": msg}


@app.get("/register")
def register_page():
    path = os.path.join(TEMPLATES_DIR, "register.html")
    return FileResponse(path, media_type="text/html")


@app.get("/register/{role}")
def register_role_page(role: str):
    role = role.lower()
    if role not in ("patient", "doctor"):
        role = "patient"
    path = os.path.join(TEMPLATES_DIR, "register.html")
    return FileResponse(path, media_type="text/html")


@app.post("/login", response_model=LoginResponse)
def login(payload: LoginRequest):
    if core.verify_doctor(USER_DB, payload.username, payload.password):
        role = "doctor"
    elif core.verify_patient(USER_DB, payload.username, payload.password):
        role = "patient"
    else:
        return {"success": False}
    token = secrets.token_urlsafe(32)
    TOKENS[token] = (payload.username, role)
    return {"success": True, "role": role, "token": token}


@app.get("/patient/login")
def patient_login_page():
    path = os.path.join(TEMPLATES_DIR, "patient_login.html")
    return FileResponse(path, media_type="text/html")


@app.get("/doctor/login")
def doctor_login_page():
    path = os.path.join(TEMPLATES_DIR, "doctor_login.html")
    return FileResponse(path, media_type="text/html")


@app.get("/doctor/advice")
def doctor_advice_page():
    path = os.path.join(TEMPLATES_DIR, "doctor_advice.html")
    return FileResponse(path, media_type="text/html")


@app.get("/logout")
def logout():
    return HTMLResponse('<html><body><script>alert("Logged out"); window.location.href="/";</script></body></html>')


@app.post("/advice")
def save_advice(payload: AdviceRequest, user=Depends(_current)):
    if user[1] != "doctor":
        raise HTTPException(status_code=403, detail="Only doctors can give advice.")
    if not payload.patient_username or not payload.advice_text.strip():
        raise HTTPException(status_code=400, detail="Patient and advice text are required.")

    advice_id = core.save_advice(USER_DB, user[0], payload.patient_username, payload.advice_text)
    return JSONResponse({"success": True, "advice_id": advice_id})


@app.get("/advice/{patient_username}")
def get_advice(patient_username: str, user=Depends(_current)):
    _doctor_or_self(patient_username, user)
    advices = core.get_advice_for_patient(USER_DB, patient_username)
    return JSONResponse(advices)


@app.get("/doctor/patient-records/{patient_username}")
def get_patient_records(patient_username: str, user=Depends(_current)):
    _doctor_or_self(patient_username, user)
    rows = _sql("SELECT datetime, hash, status, pdf, pdf_password FROM AppReports "
                "WHERE patient=? ORDER BY datetime DESC", (patient_username,))
    keys = ("datetime", "hash", "status", "pdf_report", "pdf_password")
    return JSONResponse({
        "patient": patient_username,
        "advices": core.get_advice_for_patient(USER_DB, patient_username),
        "ultrasound_records": [dict(zip(keys, r)) for r in rows],
    })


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
        # Random password created for this report's PDF.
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

    if not core.verify_doctor(USER_DB, username, password):
        raise HTTPException(status_code=403, detail="Only doctors can create reports.")
    if not _sql("SELECT 1 FROM Patients WHERE Username=?", (owner,)):
        raise HTTPException(status_code=400, detail="No patient has that username.")

    job_id = uuid.uuid4().hex[:12]
    pdf_password = secrets.token_hex(4)
    job_upload_dir = os.path.join(UPLOAD_ROOT, job_id)
    job_output_dir = os.path.join(OUTPUT_ROOT, job_id)
    os.makedirs(job_upload_dir, exist_ok=True)

    ext = os.path.splitext(file.filename or "")[1] or ".png"
    saved_path = os.path.join(job_upload_dir, f"input{ext}")
    with open(saved_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = core.run_pipeline(
            owner, saved_path, job_output_dir, password=pdf_password, detailed=detailed
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    JOBS[job_id] = result
    view = _public_job_view(job_id, result)
    _sql("INSERT INTO AppReports VALUES(?,?,?,datetime('now','+5 hours','+30 minutes'),?,?,?,?)",
         (job_id, owner, username, view["image_hash"], view["tamper_status"],
          view["files"]["pdf_report"], result.get("pdf_password")))
    return view


@app.get("/jobs/{job_id}")
def get_job(job_id: str, user=Depends(_current)):
    result = JOBS.get(job_id)
    if not result:
        raise HTTPException(status_code=404, detail="Job not found")
    _doctor_or_self(result["owner"], user)
    return _public_job_view(job_id, result)


@app.get("/files/{job_id}/{filename}")
def get_file(job_id: str, filename: str):
    # Only real job folders and plain file names are allowed. Without this
    # check, a request like /files/%2e%2e/Users.db could escape the outputs
    # folder and download the users database.
    if not JOB_ID_PATTERN.match(job_id) or filename != os.path.basename(filename):
        raise HTTPException(status_code=404, detail="File not found")

    root = os.path.realpath(OUTPUT_ROOT)
    path = os.path.realpath(os.path.join(root, job_id, filename))
    if not path.startswith(root + os.sep) or not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path)