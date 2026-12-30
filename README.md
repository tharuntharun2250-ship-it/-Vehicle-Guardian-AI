# Vehicle Guardian AI — Vehicle Overload Detection (Local Model)
## 🌐 Live Demo

- [Launch Vehicle Guardian AI](https://vehicle-guardian-ai.onrender.com)
- [GitHub Repository](https://github.com/tharuntharun2250-ship-it/-Vehicle-Guardian-AI)

Vehicle Guardian AI is a modernized portfolio application based on the original 2025 VIT B.Sc. Computer Science group capstone. It analyzes vehicle images using the **original downloaded YOLO11 Nano trained checkpoint**. Inference is performed directly on the machine, without a Roboflow inference API key.

**Safety:** Images cannot establish gross vehicle weight, axle weight or legal compliance. The system is an AI-assisted visual screening prototype. Suspected overloading must be confirmed through appropriate physical weighing.

## Features

- Offline local YOLO11 Nano inference using the supplied model checkpoint.
- Responsive dashboard, image uploads, bounding boxes, confidence and screening status.
- Secure account registration and login using scrypt-hashed passwords and HTTP-only session cookies.
- Streamlined image-only screening; no vehicle registration, highway, or location inputs.
- Private history, search and filtering, deletion, CSV export and individual reports.
- Seven-day scan activity and class analytics based on saved scans.
- Model performance page with the original reported validation metrics.
- Original dataset gallery and automatic SQLite initialization.

## Model

The provided `models/weights.pt` is kept byte-for-byte. Static checkpoint inspection confirms a YOLO11 detection model, Ultralytics 8.3.4, and the class names `normal_vehicle` and `overloaded_vehicle`. See `models/model-info.json` for the digest and user-provided Roboflow validation metrics. The published validation metrics describe the original model; they are not independently reproduced by this application.

The app uses a 0.65 screening threshold: explicit confident overload results flag Potential overload; explicit confident normal results yield Normal appearance; unclear, missing or conflicting results yield Review required. The result is not a measurement of weight.

The checkpoint is marked AGPL-3.0. A copy of this license is included under `models/LICENSE-AGPL-3.0.txt`. Ultralytics also has its own licensing terms. Before public or commercial deployment, review applicable licensing obligations and include required source and notices.

## Dataset

The source archive contains 305 image entries and 153 unique image bytes: 89 overloaded, 63 normal, and one unverified image according to folder labels. The gallery contains every unique image unchanged. The manifest retains the SHA-256 hashes and every original path, including duplicate paths. Image labels are not independently verified vehicle weight measurements.

Original academic reports and their embedded API/SMS secrets are excluded. Confirm all redistribution rights and review image privacy (e.g. plates, faces and metadata) before publishing. Automatic SMS alerts are not included.

## Run on Windows (Python 3.11+)

1. Extract the project and open the folder containing `app.py`.
2. Double-click `start-windows.bat`. It installs the CPU build of PyTorch, torchvision, Ultralytics and the application dependencies. Internet is needed for first-time package installation.
3. Open http://127.0.0.1:8002 and register or sign in.
4. Select an image and click Analyze image. The first scan initializes the model, so it may take longer.

Manual setup:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --port 8002
```

Default inference device is CPU, which avoids GPU/CUDA setup. Optional GPU acceleration requires a compatible local PyTorch CUDA build and MODEL_DEVICE=0 in the environment. Existing `data/` SQLite files remain compatible with the previous version; copying updated files over the previous installation preserves the database. No Roboflow environment variables are used by this version.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Six automated tests cover authentication, dataset integrity, account isolation, local result conversion, status interpretation, metadata and export. The tests mock the model call; the execution environment did not contain PyTorch or Ultralytics, so real checkpoint inference has not yet been verified. Test the actual model on the user's laptop before publication.

## Deployment

The FastAPI app serves the frontend and API together. Running local PyTorch inference on a cloud server needs sufficient RAM and CPU, and a free hosting tier may not be adequate. Test model startup and inference in the selected host before sharing a live link. Use persistent storage for SQLite if retaining accounts and scans.

Do not publish private academic files, databases, or images without authorization. Keep the model license and notices, and credit the original group capstone collaborators.

## Attribution

Based on the VIT 2025 Vehicle Overload Detection group capstone by Tharun P and Vetrivel B. Original model trained before this portfolio modernization.

## Updating an existing installation
Stop the server, extract this archive over your existing Vehicle-Guardian-AI folder, and keep your existing .venv/ and data/ directories. Run start-existing.bat to start without reinstalling dependencies. Previous records and their optional metadata remain in SQLite; the simplified UI no longer collects it. Legacy CSV/API metadata remains compatible with historical records.
