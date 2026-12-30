"""Vehicle Guardian AI: visual load-screening prototype based on the existing capstone."""
import csv
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import sqlite3
import time
import threading
import logging
from contextlib import contextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
for line in (ROOT / ".env").read_text().splitlines() if (ROOT / ".env").exists() else []:
    if line.strip() and not line.startswith("#") and "=" in line:
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())
MODEL_PATH = Path(os.getenv("LOCAL_MODEL_PATH", str(ROOT / "models/weights.pt")))
if not MODEL_PATH.is_absolute():
    MODEL_PATH = ROOT / MODEL_PATH
MODEL = "YOLO11 Nano · local trained weights"
MODEL_DEVICE = os.getenv("MODEL_DEVICE", "cpu")
MODEL_LOCK = threading.Lock()
LOCAL_YOLO = None
DATA = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
if not DATA.is_absolute():
    DATA = ROOT / DATA
DATA.mkdir(parents=True, exist_ok=True)
DB = DATA / "vehicle_guardian.sqlite3"
COOKIE = "vehicle_guardian_session"
SECURE = os.getenv("SECURE_COOKIES", "false").lower() == "true"
MAX_BYTES = 8 * 1024 * 1024
GLOBAL_SCAN_LIMIT = int(os.getenv("GLOBAL_SCAN_LIMIT", "1000"))
USER_SCAN_LIMIT = int(os.getenv("USER_SCAN_LIMIT", "100"))
Image.MAX_IMAGE_PIXELS = 24_000_000
MANIFEST = json.loads((ROOT / "dataset/manifest.json").read_text())
IMAGES = [ROOT / "dataset/images" / x["file"] for x in MANIFEST]
THRESHOLD = float(os.getenv("OVERLOAD_THRESHOLD", "0.65"))
OVERLOAD_CLASSES = {"overloaded", "heavy load", "excess load", "overload", "overloaded vehicle", "overloaded truck"}
NORMAL_CLASSES = {"normal", "normal load", "normal truck", "normal vehicle", "not overloaded", "non overloaded", "underloaded"}
GUIDE = {
  "Potential overload": {"summary": "The model returned a matching overload class above the configured confidence threshold.", "action": "Refer the finding for human review and a calibrated weighbridge check. Do not use image results as proof of a violation."},
  "Normal appearance": {"summary": "The model returned an explicit normal-load class above the threshold.", "action": "This is a visual assessment only; a normal appearance does not establish legal compliance."},
  "Review required": {"summary": "No decisive load-status prediction was returned, confidence was insufficient, or predictions conflicted.", "action": "Use clearer images and obtain an independent physical weight measurement if needed."}
}
@contextmanager
def db():
    connection = sqlite3.connect(DB, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()

with db() as conn:
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY, user_id INTEGER REFERENCES users(id), expires INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS scans (id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users(id), filename TEXT NOT NULL, label TEXT NOT NULL, confidence REAL, detections TEXT NOT NULL, created_at INTEGER NOT NULL, status TEXT NOT NULL, vehicle TEXT NOT NULL DEFAULT "", vehicle_type TEXT NOT NULL DEFAULT "", highway TEXT NOT NULL DEFAULT "", latitude REAL, longitude REAL);
    CREATE TABLE IF NOT EXISTS attempts (user_id INTEGER REFERENCES users(id), created_at INTEGER NOT NULL);
    """)

app = FastAPI(title="Vehicle Guardian AI", version="1.0.0", docs_url="/api/docs", redoc_url=None)
app.mount("/assets", StaticFiles(directory=ROOT / "static"), name="assets")
app.mount("/dataset/images", StaticFiles(directory=ROOT / "dataset/images"), name="dataset")

class Credentials(BaseModel):
    email: str
    password: str
    name: str = ""

def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()

def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    result = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1)
    return salt + ":" + result.hex()

def current_user(request, required=True):
    token = request.cookies.get(COOKIE, "")
    with db() as conn:
        user = conn.execute("SELECT users.id, users.name, users.email FROM sessions JOIN users ON users.id=sessions.user_id WHERE token_hash=? AND expires>?", (digest(token), int(time.time()))).fetchone()
    if user is None and required:
        raise HTTPException(401, "Sign in to scan an image or view your saved results.")
    return dict(user) if user else None

def set_session(response, user_id):
    token = secrets.token_urlsafe(32)
    with db() as conn:
        conn.execute("DELETE FROM sessions WHERE expires<=?", (int(time.time()),))
        conn.execute("INSERT INTO sessions VALUES(?,?,?)", (digest(token), user_id, int(time.time()) + 86400 * 7))
    response.set_cookie(COOKIE, token, httponly=True, secure=SECURE, samesite="strict", max_age=86400*7)

@app.get("/")
def home():
    return FileResponse(ROOT / "static/index.html")

@app.get("/api/status")
def status():
    return {"model": MODEL, "configured": MODEL_PATH.is_file(), "dataset_count": len(IMAGES), "classes": list(GUIDE), "threshold": THRESHOLD, "inference_mode":"local", "device": MODEL_DEVICE}

@app.get("/api/me")
def me(request: Request):
    return {"user": current_user(request, False)}

@app.post("/api/register")
def register(data: Credentials, response: Response):
    email, name = data.email.strip().lower(), data.name.strip()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email) or len(email) > 254 or not 2 <= len(name) <= 80:
        raise HTTPException(400, "Enter a valid name and email address.")
    if not 8 <= len(data.password) <= 128:
        raise HTTPException(400, "Password must contain 8–128 characters.")
    password_hash = hash_password(data.password)
    try:
        with db() as conn:
            user_id = conn.execute("INSERT INTO users(name,email,password) VALUES(?,?,?)", (name, email, password_hash)).lastrowid
    except sqlite3.IntegrityError:
        raise HTTPException(409, "An account already exists with this email.")
    set_session(response, user_id)
    return {"user": {"id": user_id, "name": name, "email": email}}

@app.post("/api/login")
def login(data: Credentials, response: Response):
    if len(data.password) > 128 or len(data.email) > 254:
        raise HTTPException(400, "Invalid credentials.")
    with db() as conn:
        user = conn.execute("SELECT * FROM users WHERE email=?", (data.email.strip().lower(),)).fetchone()
    if not user or not hmac.compare_digest(hash_password(data.password, user["password"].split(":")[0]), user["password"]):
        raise HTTPException(401, "Invalid email or password.")
    set_session(response, user["id"])
    return {"user": {"id": user["id"], "name": user["name"], "email": user["email"]}}

@app.post("/api/logout")
def logout(request: Request, response: Response):
    with db() as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash=?", (digest(request.cookies.get(COOKIE, "")),))
    response.delete_cookie(COOKIE, secure=SECURE, samesite="strict", httponly=True)
    return {"ok": True}

@app.get("/api/dataset")
def dataset(offset: int = 0, limit: int = 24):
    offset, limit = max(0, offset), max(1, min(48, limit))
    return {"count": len(MANIFEST), "images": [{"name": p["file"], "url": "/dataset/images/" + p["file"], "label": p["label"]} for p in MANIFEST[offset:offset+limit]]}

def prepare_image(raw):
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            if opened.format not in ("JPEG", "PNG", "WEBP"):
                raise ValueError("Unsupported image")
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.thumbnail((1600, 1600))
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=90)
            return buffer.getvalue(), image.size
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Choose a valid JPEG, PNG or WebP image.")

def load_local_model():
    """Load only the supplied, trusted checkpoint. Do not accept model uploads from web clients."""
    global LOCAL_YOLO
    if not MODEL_PATH.is_file():
        raise HTTPException(503, "Local model weights are missing. Place weights.pt in the models folder.")
    if LOCAL_YOLO is None:
        try:
            os.environ.setdefault("YOLO_AUTOINSTALL", "false")
            os.environ.setdefault("YOLO_CONFIG_DIR", str(DATA / "ultralytics"))
            from ultralytics import YOLO, settings
            settings.update({"sync": False})
            LOCAL_YOLO = YOLO(str(MODEL_PATH), task="detect")
        except ImportError:
            raise HTTPException(503, "Local AI dependencies are missing. Run start-windows.bat to install them.")
        except Exception:
            logging.exception("Unable to load local checkpoint")
            raise HTTPException(503, "Could not load the trained checkpoint. Check the server terminal for details.")
    return LOCAL_YOLO

def local_predictions(results):
    predictions = []
    for result in results:
        if result.boxes is None:
            continue
        coordinates = result.boxes.xywh.detach().cpu().tolist()
        confidences = result.boxes.conf.detach().cpu().tolist()
        classes = result.boxes.cls.detach().cpu().tolist()
        for (x, y, w, h), confidence, cls in zip(coordinates, confidences, classes):
            predictions.append({"class": str(result.names[int(cls)]), "confidence": float(confidence),
                                "x": float(x), "y": float(y), "width": float(w), "height": float(h)})
    return {"predictions": predictions}

def infer(image):
    try:
        with MODEL_LOCK:
            model = load_local_model()
            with Image.open(io.BytesIO(image)) as opened:
                rgb = opened.convert("RGB")
                results = model.predict(source=rgb, imgsz=640, conf=0.15, device=MODEL_DEVICE, verbose=False)
                return local_predictions(results)
    except HTTPException:
        raise
    except Exception:
        logging.exception("Local model inference failed")
        raise HTTPException(502, "Local model inference failed. Check the server terminal for details.")

def normalize(result):
    predictions = []
    for p in result.get("predictions", []):
        if not isinstance(p, dict):
            continue
        try:
            confidence = float(p["confidence"])
            if not 0 <= confidence <= 1:
                continue
            item = {"label": str(p["class"])[:100], "confidence": confidence}
            if all(k in p for k in ("x", "y", "width", "height")):
                box = [float(p[k]) for k in ("x", "y", "width", "height")]
                if all(abs(v) < 1e6 for v in box):
                    item["box"] = box
            predictions.append(item)
        except (TypeError, KeyError, ValueError):
            continue
    return sorted(predictions, key=lambda p: p["confidence"], reverse=True)

def canonical(label):
    return re.sub(r"\s+", " ", label.lower().replace("_", " ").replace("-", " ")).strip()

def assess(detections):
    overload = [p for p in detections if canonical(p["label"]) in OVERLOAD_CLASSES and p["confidence"] >= THRESHOLD]
    normal = [p for p in detections if canonical(p["label"]) in NORMAL_CLASSES and p["confidence"] >= THRESHOLD]
    if overload and not normal:
        return "Potential overload", overload[0]
    if normal and not overload:
        return "Normal appearance", normal[0]
    return "Review required", detections[0] if detections else {"label":"No detection", "confidence":None}

@app.post("/api/predict")
async def predict(request: Request, file: UploadFile = File(...), vehicle: str = Form(""), vehicle_type: str = Form(""), highway: str = Form(""), latitude: str = Form(""), longitude: str = Form("")):
    user = current_user(request)
    vehicle, vehicle_type, highway = vehicle.strip()[:40], vehicle_type.strip()[:40], highway.strip()[:60]
    try:
        lat = float(latitude) if latitude.strip() else None
        lon = float(longitude) if longitude.strip() else None
        if (lat is None) != (lon is None) or (lat is not None and not (-90 <= lat <= 90 and -180 <= lon <= 180)):
            raise ValueError()
    except ValueError:
        raise HTTPException(400, "Enter both valid latitude and longitude, or leave both blank.")
    raw = await file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image must be smaller than 8 MB.")
    image, size = prepare_image(raw)
    now = int(time.time())
    with db() as conn:
        conn.execute("DELETE FROM attempts WHERE created_at<?", (now - 3600,))
        if conn.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] >= GLOBAL_SCAN_LIMIT:
            raise HTTPException(429, "The workspace scan limit has been reached. Try again later.")
        if conn.execute("SELECT COUNT(*) FROM attempts WHERE user_id=?", (user["id"],)).fetchone()[0] >= USER_SCAN_LIMIT:
            raise HTTPException(429, "Hourly scan limit reached. Try again later.")
        conn.execute("INSERT INTO attempts VALUES(?,?)", (user["id"], now))
    from starlette.concurrency import run_in_threadpool
    result = await run_in_threadpool(infer, image)
    detections = normalize(result)
    screen_status, top = assess(detections)
    filename = Path(file.filename or "image.jpg").name[:150]
    with db() as conn:
        scan_id = conn.execute("INSERT INTO scans(user_id,filename,label,confidence,detections,created_at,status,vehicle,vehicle_type,highway,latitude,longitude) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (user["id"], filename, top["label"], top["confidence"], json.dumps(detections), now,screen_status,vehicle,vehicle_type,highway,lat,lon)).lastrowid
    return {"id": scan_id, "filename": filename, "label": top["label"], "confidence": top["confidence"], "detections": detections, "image_size":list(size), "created_at": now, "status":screen_status, "vehicle":vehicle,"vehicle_type":vehicle_type,"highway":highway,"latitude":lat,"longitude":lon, "advisory": GUIDE[screen_status]}

def scan_rows(user_id):
    with db() as conn:
        rows = conn.execute("SELECT id, filename, label, confidence, detections, created_at, status, vehicle, vehicle_type, highway, latitude, longitude FROM scans WHERE user_id=? ORDER BY id DESC", (user_id,)).fetchall()
    return [dict(row) | {"detections": json.loads(row["detections"])} for row in rows]

@app.get("/api/history")
def history(request: Request):
    return {"scans": scan_rows(current_user(request)["id"])}

@app.delete("/api/history/{scan_id}")
def delete_scan(scan_id: int, request: Request):
    with db() as conn:
        changed = conn.execute("DELETE FROM scans WHERE id=? AND user_id=?", (scan_id, current_user(request)["id"])).rowcount
    if not changed:
        raise HTTPException(404, "Scan not found.")
    return {"ok":True}

@app.get("/api/export")
def export(request: Request):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Date (UTC)", "File", "Screening status", "Model label", "Confidence (%)", "Detections", "Vehicle identifier", "Vehicle type", "Highway", "Latitude", "Longitude"])
    for row in scan_rows(current_user(request)["id"]):
        filename = row["filename"]
        if filename.startswith(("=", "+", "-", "@", "\t", "\r")):
            filename = "'" + filename
        label = row["label"]
        if label.startswith(("=", "+", "-", "@", "\t", "\r")):
            label = "'" + label
        def safe(value):
            value = str(value or "")
            return "'" + value if value.startswith(("=", "+", "-", "@", "\t", "\r")) else value
        writer.writerow([time.strftime("%Y-%m-%d %H:%M",time.gmtime(row["created_at"])), filename, row["status"], label, round(row["confidence"]*100,2) if row["confidence"] is not None else "", len(row["detections"]),safe(row["vehicle"]),safe(row["vehicle_type"]),safe(row["highway"]),row["latitude"],row["longitude"]])
    return StreamingResponse(iter([output.getvalue()]), media_type="text/csv; charset=utf-8", headers={"Content-Disposition":"attachment; filename=vehicle-guardian-history.csv"})

@app.get("/api/diseases")
def diseases():
    return GUIDE
