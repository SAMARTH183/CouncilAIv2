# CouncilAI – CT Diagnostic Tool (No-AI Edition)

CT scan analysis using a 3-model feature-based scoring council.
 All detection is done by classical
image processing algorithms directly on the uploaded image.

---

## Quick Start (3 steps)

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Python 3.10+ required.** Use a virtual environment (recommended):
> ```bash
> python -m venv venv
> source venv/bin/activate        # macOS / Linux
> venv\Scripts\activate           # Windows
> pip install -r requirements.txt
> ```

### Step 2 — Start the backend

```bash
python main.py
```

You should see:
```
[startup] CouncilAI CT backend v1.3 – mode=feature-based
[startup] ✅ Frontend → open http://127.0.0.1:8000/app in your browser
```

### Step 3 — Open the frontend

Visit **http://127.0.0.1:8000/app** in your browser.

> Or open `index.html` directly — but upload will fail due to CORS.
> Use the `/app` route instead.

---

## Test with the included DICOM file

Upload **`demo_scan.dcm`** using the "Analyze Scan" button.  
It's a real GE HiSpeed CT DICOM (2004).

---

## How detection works (no AI)

| Model proxy       | Algorithm                                             | Weight |
|-------------------|-------------------------------------------------------|--------|
| Swin UNETR        | Hough circle transform + connected blob analysis      | 40%    |
| Faster R-CNN      | L/R asymmetry index + nodule-range density ratio      | 35%    |
| EfficientNet-B7   | Local texture entropy + parenchyma std-dev            | 25%    |

Council verdict thresholds:
- **> 0.80 (2+ models)** → High Probability of Abnormality  
- **> 0.80 (1 model)**   → Moderate-High  
- **> 0.60 aggregate**   → Moderate – Monitor  
- **≤ 0.60**             → Low Probability / Clear  

---

## API Endpoints

| Method | Path          | Description                          |
|--------|---------------|--------------------------------------|
| GET    | `/`           | Service info + JSON                  |
| GET    | `/health`     | Health check                         |
| GET    | `/app`        | Frontend HTML                        |
| POST   | `/analyze/ct` | Full analysis — all 5 outputs        |
| POST   | `/report/ct`  | Doctor-ready report only             |
| POST   | `/heatmap/ct` | Heatmap data only                    |
| GET    | `/docs`       | Swagger UI (interactive API docs)    |

### 5 Output Layers

1. **Diagnosis Result** — tumor detected / no tumor  
2. **Confidence Score** — per-model + weighted aggregate  
3. **Highlighted Abnormality Region** — heatmap grid + bounding boxes  
4. **Deterministic Diagnostic Explanation** — clinical text  
5. **Doctor-Ready Diagnostic Report** — full structured report  

---

## Accepted Inputs

- CT DICOM (`.dcm`, Modality = CT)
- JPEG (`.jpg` / `.jpeg`)
- PNG (`.png`)

---

## Project Structure

```
councilai/
├── main.py                        # FastAPI app + 4-layer validation
├── index.html                     # Frontend (no build step needed)
├── demo_scan.dcm                  # Test CT DICOM (GE HiSpeed, 2004)
├── requirements.txt               # pip install -r requirements.txt
├── preprocessing/
│   ├── ct_validator.py            # DICOM validation (layers 3–4)
│   ├── dicom_handler.py           # Pixel extraction + normalisation
│   └── image_handler.py          # JPEG/PNG handling
├── model_councils/
│   └── ct_module.py              # Feature extraction + 3-model scoring
├── agentic_ai/
│   ├── reasoning_engine.py       # Deterministic reporting engine
│   └── prompts.py                # (empty — no AI prompts used)
└── generated_outputs/
    ├── reports/
    └── temp_heatmaps/
```

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'cv2'`**  
→ Run `pip install opencv-python`



**Port already in use**  
→ Use `--port 8001` (or any free port)

**Upload rejected: "Not a CT scan"**  
→ Only CT DICOM files are accepted (Modality=CT). Use `demo_scan.dcm` to test.
