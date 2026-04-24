
import os
import sys
import uuid
import json
import traceback
import numpy as np
from http.server import BaseHTTPRequestHandler, HTTPServer
from email.parser import BytesParser
from email import policy as email_policy


# ── Numpy → JSON encoder ───────────────────────────────────────────────────────

class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):  return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray):  return obj.tolist()
        return super().default(obj)

def _safe_json(data) -> bytes:
    return json.dumps(data, cls=_NumpyEncoder).encode("utf-8")


# ── Application imports ────────────────────────────────────────────────────────

from preprocessing.dicom_handler  import load_and_preprocess_dicom
from preprocessing.ct_validator   import validate_ct_dicom
from preprocessing.image_handler  import detect_image_type, load_and_preprocess_image, image_type_label
from model_councils.ct_module     import CTCouncil
from agentic_ai.reasoning_engine  import (
    generate_clinical_report,
    build_diagnosis_result,
    generate_heatmap_data,
    build_doctor_report,
    build_ct_slice_base64,
)

ct_council = CTCouncil()

TEMP_DIR = os.path.join("sample_inputs", "temp")
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(os.path.join("generated_outputs", "reports"), exist_ok=True)


# ── Multipart form parser ──────────────────────────────────────────────────────

def _parse_multipart(raw_body: bytes, content_type: str):
    """Parse multipart/form-data. Returns {name: (filename, bytes)} or {name: str}."""
    msg_bytes = b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + raw_body
    msg = BytesParser(policy=email_policy.compat32).parsebytes(msg_bytes)
    result = {}
    if msg.is_multipart():
        for part in msg.get_payload():
            disp = part.get("Content-Disposition", "")
            params = {}
            for item in disp.split(";"):
                item = item.strip()
                if "=" in item:
                    k, v = item.split("=", 1)
                    params[k.strip()] = v.strip().strip('"')
            name     = params.get("name", "")
            filename = params.get("filename", None)
            payload  = part.get_payload(decode=True)
            if filename is not None:
                result[name] = (filename, payload or b"")
            else:
                result[name] = payload.decode("utf-8", errors="replace") if payload else ""
    return result


# ── Core validation / analysis ────────────────────────────────────────────────

def _validate_and_load(filename: str, file_bytes: bytes, temp_path: str):
    ext_lower  = os.path.splitext(filename)[1].lower() if filename else ""
    image_type = detect_image_type(file_bytes)

    if image_type is not None:
        label = image_type_label(image_type)
        print(f"[validate] Detected {label} image: {filename}")
        img = load_and_preprocess_image(file_bytes)
        if img is None:
            raise ValueError(json.dumps({
                "rejected": True, "layer": "Image decode", "input_type": label,
                "reason": f"Could not decode the {label} image.",
                "fix": "Upload a valid, uncorrupted JPEG or PNG.",
            }))
        val_result = {
            "input_type": label, "is_ct": True, "modality_found": label,
            "reason": f"Valid {label} image accepted.",
            "tags": {"patient_id": "PT-UNKNOWN", "patient_name": "Anonymous",
                     "study_date": "Unknown", "modality": label,
                     "body_part": "Unknown", "institution": "Unknown"},
            "ds_full": None, "raw_pixel_slice": None,
        }
        return val_result, img

    if ext_lower != ".dcm":
        raise ValueError(json.dumps({
            "rejected": True, "layer": "1 – File type",
            "reason": f"Unsupported file type '{(ext_lower.upper() or '(none)')}'.",
            "fix": "Upload a CT DICOM (.dcm), JPEG, or PNG file.",
        }))

    has_magic = len(file_bytes) > 132 and file_bytes[128:132] == b"DICM"
    has_old   = len(file_bytes) > 4   and file_bytes[0:2] in (b"\x02\x00", b"\x08\x00")
    if not has_magic and not has_old:
        raise ValueError(json.dumps({
            "rejected": True, "layer": "2 – DICOM file structure",
            "reason": "File has no valid DICOM header.",
            "fix": "Export the CT scan from your PACS as a proper DICOM file.",
        }))

    with open(temp_path, "wb") as f:
        f.write(file_bytes)

    val = validate_ct_dicom(temp_path)
    val["input_type"] = "DICOM"
    if not val["is_ct"]:
        raise ValueError(json.dumps({
            "rejected": True, "layer": "3 – DICOM Modality",
            "reason": val["reason"],
            "modality_found": val.get("modality_found", "?"),
            "fix": f"This is not a CT scan (Modality='{val.get('modality_found','?')}').",
        }))

    img, raw_slice = load_and_preprocess_dicom(temp_path, preloaded_ds=val.get("ds_full"))
    if img is None:
        raise ValueError(json.dumps({
            "rejected": True, "layer": "4 – CT pixel data",
            "reason": "Could not extract pixel data from this DICOM file.",
            "fix": "Install pylibjpeg + pylibjpeg-libjpeg or re-export as uncompressed.",
        }))

    val["raw_pixel_slice"] = raw_slice
    return val, img


def _run_analysis(filename: str, file_bytes: bytes) -> dict:
    temp_path = os.path.join(TEMP_DIR, f"ct_{uuid.uuid4().hex}.dcm")
    print(f"\n[analyze] {filename}  {len(file_bytes)/1024:.1f} KB")
    try:
        val, img = _validate_and_load(filename, file_bytes, temp_path)
        tags     = val.get("tags", {})

        is_dicom        = val.get("input_type") not in ("JPEG", "PNG")
        dicom_ds        = val.get("ds_full")         if is_dicom else None
        raw_pixel_slice = val.get("raw_pixel_slice") if is_dicom else None

        council_results = ct_council.run_hierarchical_detection(
            img, dicom_ds=dicom_ds, raw_pixel_array=raw_pixel_slice
        )
        if "error" in council_results:
            raise RuntimeError(council_results["error"])

        diagnosis   = build_diagnosis_result(council_results)
        heatmap     = generate_heatmap_data(council_results)
        explanation = generate_clinical_report(council_results)
        patient_info = {
            "patient_id":   tags.get("patient_id",   "PT-UNKNOWN"),
            "patient_name": tags.get("patient_name", "Anonymous"),
            "scan_date":    tags.get("study_date",   "Unknown"),
            "body_part":    tags.get("body_part",    "Abdomen"),
            "institution":  tags.get("institution",  "Unknown"),
            "modality":     "CT Scan",
        }
        report = build_doctor_report(council_results, diagnosis, heatmap, explanation, patient_info)

        swin   = council_results["scores"].get("SwinUNETR_volumetric_segmentation", 0.0)
        rcnn   = council_results["scores"].get("FasterRCNN_lesion_detection",       0.0)
        effnet = council_results["scores"].get("EfficientNetB7_classification",     0.0)
        avg    = council_results.get("average_confidence", 0.0)
        alert  = "AI ALERT" if avg > 0.75 else "WARNING" if avg > 0.60 else "CLEAR"

        print(f"[analyze] Done: {diagnosis['primary_finding']}  avg={avg:.3f}")

        return {
            "status": "success",
            "validation": {"passed_layers": 4, "modality": "CT",
                           "confirmed_ct": True, "input_type": val.get("input_type", "DICOM")},
            "diagnosis_result": {
                "primary_finding":   diagnosis["primary_finding"],
                "finding_code":      diagnosis["finding_code"],
                "verdict":           diagnosis["verdict"],
                "severity":          diagnosis["severity"],
                "severity_color":    diagnosis["severity_color"],
                "overall_alert":     alert,
                "fleischner_action": diagnosis.get("fleischner_action", ""),
            },
            "confidence_scores": diagnosis["confidence_scores"],
            "model_consensus": {
                "Swin UNETR":      round(swin,   4),
                "Faster R-CNN":    round(rcnn,   4),
                "EfficientNet-B7": round(effnet, 4),
            },
            "diagnostic_findings": [
                {"name": "Volumetric Anomaly (Swin UNETR)",
                 "severity_label": "CRITICAL" if swin>0.8 else "WARNING" if swin>0.6 else "CLEAR",
                 "confidence_score": round(swin, 4),
                 "description": "Segmentation indicates a structurally distinct region."},
                {"name": "Lesion Detection (Faster R-CNN)",
                 "severity_label": "CRITICAL" if rcnn>0.8 else "WARNING" if rcnn>0.6 else "CLEAR",
                 "confidence_score": round(rcnn, 4),
                 "description": "Bounding box localized around potential irregular tissue."},
                {"name": "Tissue Classification (EfficientNet-B7)",
                 "severity_label": "CRITICAL" if effnet>0.8 else "WARNING" if effnet>0.6 else "CLEAR",
                 "confidence_score": round(effnet, 4),
                 "description": "Classification of tissue abnormality type."},
            ],
            "heatmap": {
                "hotspots":       heatmap["hotspots"],
                "bounding_boxes": heatmap["bounding_boxes"],
                "heatmap_grid":   heatmap["heatmap_grid"],
                "overlay_color":  heatmap["overlay_color"],
                "intensity_max":  heatmap["intensity_max"],
                "heatmap_base64": heatmap.get("heatmap_base64", ""),
            },
            "clinical_report": explanation,
            "doctor_report":   report,
            "patient_info":    patient_info,
            "ct_slice_base64": build_ct_slice_base64(
                img, windowed_image=council_results.get("windowed_image")
            ),
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# ── HTTP handler ───────────────────────────────────────────────────────────────

class CouncilHandler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        print(f"[http] {self.address_string()} - {fmt % args}")

    def _send_json(self, status: int, data: dict):
        body = _safe_json(data)
        self.send_response(status)
        self.send_header("Content-Type",   "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, body_bytes: bytes):
        self.send_response(200)
        self.send_header("Content-Type",   "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body_bytes)))
        self._cors()
        self.end_headers()
        self.wfile.write(body_bytes)

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin",  "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length else b""

    def _parse_upload(self):
        ct   = self.headers.get("Content-Type", "")
        body = self._read_body()
        parts = _parse_multipart(body, ct)
        if "file" not in parts:
            raise ValueError("No 'file' field in multipart form data.")
        filename, file_bytes = parts["file"]
        return (filename or "upload"), file_bytes

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", ""):
            self._send_json(200, {
                "status": "running", "version": "1.4.0",
                "accepted_inputs": ["CT DICOM (.dcm)", "JPEG (.jpg/.jpeg)", "PNG (.png)"],
                "endpoints": {
                    "frontend": "GET  /app        – open in browser",
                    "analyze":  "POST /analyze/ct – full analysis (5 outputs)",
                    "report":   "POST /report/ct  – doctor report only",
                    "heatmap":  "POST /heatmap/ct – heatmap only",
                    "health":   "GET  /health",
                },
            })
        elif path == "/health":
            self._send_json(200, {"status": "ok", "validation_layers": 4,
                                  "outputs": 5, "accepted_inputs": ["DICOM","JPEG","PNG"]})
        elif path == "/app":
            try:
                with open("index.html", "rb") as f:
                    self._send_html(f.read())
            except FileNotFoundError:
                self._send_json(404, {"error": "index.html not found"})
        else:
            self._send_json(404, {"error": f"Not found: {path}"})

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/analyze/ct":
            self._ep_analyze()
        elif path == "/report/ct":
            self._ep_report()
        elif path == "/heatmap/ct":
            self._ep_heatmap()
        else:
            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

    def _ep_analyze(self):
        try:
            filename, file_bytes = self._parse_upload()
            result = _run_analysis(filename, file_bytes)
            self._send_json(200, result)
        except ValueError as e:
            try:    detail = json.loads(str(e))
            except: detail = str(e)
            self._send_json(422, {"detail": detail})
        except Exception as e:
            traceback.print_exc()
            self._send_json(500, {"detail": str(e)})

    def _ep_report(self):
        try:
            filename, file_bytes = self._parse_upload()
            temp_path = os.path.join(TEMP_DIR, f"rpt_{uuid.uuid4().hex}.dcm")
            try:
                val, img        = _validate_and_load(filename, file_bytes, temp_path)
                council_results = ct_council.run_hierarchical_detection(img)
                diagnosis       = build_diagnosis_result(council_results)
                heatmap_d       = generate_heatmap_data(council_results)
                explanation     = generate_clinical_report(council_results)
                patient_info    = {"patient_id": val.get("tags", {}).get("patient_id", "PT-UNKNOWN")}
                report          = build_doctor_report(council_results, diagnosis, heatmap_d, explanation, patient_info)
                self._send_json(200, {"status": "success", "report": report})
            finally:
                if os.path.exists(temp_path): os.remove(temp_path)
        except ValueError as e:
            try:    detail = json.loads(str(e))
            except: detail = str(e)
            self._send_json(422, {"detail": detail})
        except Exception as e:
            traceback.print_exc()
            self._send_json(500, {"detail": str(e)})

    def _ep_heatmap(self):
        try:
            filename, file_bytes = self._parse_upload()
            temp_path = os.path.join(TEMP_DIR, f"hm_{uuid.uuid4().hex}.dcm")
            try:
                val, img        = _validate_and_load(filename, file_bytes, temp_path)
                council_results = ct_council.run_hierarchical_detection(img)
                heatmap_d       = generate_heatmap_data(council_results)
                self._send_json(200, {"status": "success", "heatmap": heatmap_d})
            finally:
                if os.path.exists(temp_path): os.remove(temp_path)
        except ValueError as e:
            try:    detail = json.loads(str(e))
            except: detail = str(e)
            self._send_json(422, {"detail": detail})
        except Exception as e:
            traceback.print_exc()
            self._send_json(500, {"detail": str(e)})


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    HOST = "127.0.0.1"
    PORT = int(os.environ.get("PORT", 8000))

    print(f"[startup] CouncilAI CT backend v1.4 — stdlib http.server (no FastAPI/uvicorn)")
    print(f"[startup] Accepts: CT DICOM (.dcm) | JPEG (.jpg/.jpeg) | PNG (.png)")
    print(f"[startup] Outputs: Diagnosis / Confidence / Heatmap / Explanation / Report")
    print(f"[startup] ✅ Frontend → open http://{HOST}:{PORT}/app")
    print(f"[startup] Stop with Ctrl+C\n")

    server = HTTPServer((HOST, PORT), CouncilHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[shutdown] Server stopped.")
        server.server_close()
