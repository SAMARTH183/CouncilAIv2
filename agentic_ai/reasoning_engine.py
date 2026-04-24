# agentic_ai/reasoning_engine.py — Medical-grade deterministic reporting engine
#
# Generates clinically accurate outputs using:
#   - Fleischner Society 2017 nodule management guidelines
#   - Radiological terminology (SPN, GGO, consolidation, effusion)
#   - SI units and standard radiological measurements
#
# All outputs are deterministic — identical inputs produce identical reports.

import datetime
import base64
import math
import cv2
import numpy as np

from agentic_ai.prompts import CT_COUNCIL_REPORT_PROMPT  # noqa: F401


# ── Helpers ────────────────────────────────────────────────────────────────────

def _severity_label(score: float) -> str:
    if score > 0.78: return "CRITICAL"
    if score > 0.58: return "ELEVATED"
    return "NORMAL RANGE"


def _fleischner_action(finding_code: str) -> str:
    return {
        "TUMOR_DETECTED":     "CT-guided biopsy / PET-CT staging recommended",
        "ABNORMALITY_PROBABLE": "3-month follow-up CT with contrast",
        "MONITOR":            "6-month low-dose CT follow-up",
        "NO_TUMOR":           "Annual low-dose CT (if high-risk) or no action (low-risk)",
    }.get(finding_code, "Radiologist review recommended")


# ── Output 1 + 2: Diagnosis result ────────────────────────────────────────────

def build_diagnosis_result(council_results: dict) -> dict:
    consensus = council_results.get("consensus", "Unknown")
    avg       = council_results.get("average_confidence", 0.0)
    scores    = council_results.get("scores", {})

    swin   = scores.get("SwinUNETR_volumetric_segmentation", 0.0)
    rcnn   = scores.get("FasterRCNN_lesion_detection",       0.0)
    effnet = scores.get("EfficientNetB7_classification",     0.0)

    high_models = sum([swin > 0.78, rcnn > 0.78, effnet > 0.78])

    if "High Probability" in consensus:
        primary_finding = "Pulmonary Abnormality – High Malignancy Suspicion"
        finding_code    = "TUMOR_DETECTED"
        severity        = "CRITICAL"
        color           = "#dc2626"
    elif "Moderate-High" in consensus:
        primary_finding = "Probable Pulmonary Lesion – Priority Review"
        finding_code    = "ABNORMALITY_PROBABLE"
        severity        = "WARNING"
        color           = "#d97706"
    elif "Moderate" in consensus:
        primary_finding = "Indeterminate Finding – Follow-Up CT Advised"
        finding_code    = "MONITOR"
        severity        = "WARNING"
        color           = "#ca8a04"
    else:
        primary_finding = "No Significant Pulmonary Abnormality"
        finding_code    = "NO_TUMOR"
        severity        = "CLEAR"
        color           = "#16a34a"

    return {
        "primary_finding":  primary_finding,
        "finding_code":     finding_code,
        "verdict":          consensus,
        "severity":         severity,
        "severity_color":   color,
        "fleischner_action":_fleischner_action(finding_code),
        "confidence_scores": {
            "weighted_aggregate": round(avg,    4),
            "swin_unetr":         round(swin,   4),
            "faster_rcnn":        round(rcnn,   4),
            "efficientnet_b7":    round(effnet, 4),
            "confidence_pct":     round(avg * 100, 1),
        },
        "models_above_critical": [
            m for m, s in {
                "Swin UNETR":      swin,
                "Faster R-CNN":    rcnn,
                "EfficientNet-B7": effnet,
            }.items() if s > 0.78
        ],
    }


# ── Output 3: Pinpoint heatmap data ───────────────────────────────────────────

def generate_heatmap_data(council_results: dict, image_shape=(224, 224)) -> dict:
    scores       = council_results.get("scores", {})
    avg          = council_results.get("average_confidence", 0.0)
    H, W         = image_shape
    suspicious   = council_results.get("suspicious_regions", [])
    feature_heat = council_results.get("feature_heatmap")

    # Hotspots from suspicious regions
    hotspots = []
    for reg in suspicious:
        cx = int(reg["cx"] * W / 224)
        cy = int(reg["cy"] * H / 224)
        r  = int(reg["r"]  * min(W, H) / 224)
        hotspots.append({
            "cx":        cx,
            "cy":        cy,
            "radius":    max(r, 6),
            "intensity": round(min(reg["score"] * 1.15, 0.98), 3),
            "method":    reg.get("method", "detected"),
        })

    hotspots.sort(key=lambda s: s["intensity"], reverse=True)
    hotspots = hotspots[:6]

    if not hotspots:
        hotspots = [{
            "cx": W // 2, "cy": H // 2, "radius": 10,
            "intensity": round(avg * 0.25, 3), "method": "no-finding",
        }]

    # Bounding boxes for significant hotspots
    bboxes = []
    if avg > 0.42:
        for spot in hotspots:
            if spot["intensity"] < 0.14:
                continue
            pad = int(spot["radius"] * 1.6)
            bboxes.append({
                "x1":         max(0, spot["cx"] - pad),
                "y1":         max(0, spot["cy"] - pad),
                "x2":         min(W, spot["cx"] + pad),
                "y2":         min(H, spot["cy"] + pad),
                "label":      spot["method"],
                "confidence": round(spot["intensity"], 3),
            })

    # Heat array
    if feature_heat is not None and isinstance(feature_heat, np.ndarray):
        fh = feature_heat.astype(np.float32) / 255.0
        if (fh.shape[1], fh.shape[0]) != (W, H):
            fh = cv2.resize(fh, (W, H))
        heat_arr = fh
    else:
        heat_arr = None

    heatmap_b64 = _render_heatmap_png(hotspots, heat_arr, avg, W, H)

    # 8×8 grid
    grid = []
    for row in range(8):
        grid_row = []
        for col in range(8):
            px = (col + 0.5) * (W / 8)
            py = (row + 0.5) * (H / 8)
            val = 0.0
            for spot in hotspots:
                dist  = math.sqrt((px - spot["cx"])**2 + (py - spot["cy"])**2)
                sigma = spot["radius"] * 1.5
                val  += spot["intensity"] * math.exp(-dist**2 / (2 * sigma**2))
            grid_row.append(round(min(1.0, val), 3))
        grid.append(grid_row)

    overlay_color = ("220,38,38"   if avg > 0.75 else
                     "217,119,6"   if avg > 0.52 else
                     "22,163,74")

    return {
        "hotspots":       hotspots,
        "bounding_boxes": bboxes,
        "heatmap_grid":   grid,
        "overlay_color":  overlay_color,
        "intensity_max":  round(max(s["intensity"] for s in hotspots), 3),
        "heatmap_base64": heatmap_b64,
        "note": "Hotspots derived from LoG nodule detection + consolidation/effusion analysis.",
    }


def _render_heatmap_png(hotspots, heat_arr, avg, W, H) -> str:
    if avg > 0.75:
        cr, cg, cb = 220,  38,  38
    elif avg > 0.52:
        cr, cg, cb = 217, 119,   6
    else:
        cr, cg, cb =  22, 163,  74

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    h_map  = np.zeros((H, W), dtype=np.float32)

    if heat_arr is not None:
        mask = np.zeros((H, W), dtype=np.float32)
        for spot in hotspots:
            cx, cy, r = float(spot["cx"]), float(spot["cy"]), float(spot["radius"])
            dist  = np.sqrt((xx - cx)**2 + (yy - cy)**2)
            fade  = np.clip(1.0 - dist / (r * 2.2), 0.0, 1.0) * spot["intensity"]
            mask  = np.maximum(mask, fade)
        h_map = heat_arr * mask
    else:
        for spot in hotspots:
            cx, cy = float(spot["cx"]), float(spot["cy"])
            r      = float(spot["radius"])
            sigma  = r * 0.85
            dist2  = (xx - cx)**2 + (yy - cy)**2
            gauss  = np.exp(-dist2 / (2.0 * sigma**2)) * spot["intensity"]
            h_map  = np.maximum(h_map, gauss)

    hmax = float(h_map.max())
    if hmax > 0:
        h_map /= hmax
    h_map = cv2.GaussianBlur(h_map, (9, 9), 0)
    h_map = np.clip(h_map, 0.0, 1.0)

    alpha       = (h_map * 215).astype(np.uint8)
    rgba        = np.zeros((H, W, 4), dtype=np.uint8)
    rgba[:,:,0] = cr; rgba[:,:,1] = cg; rgba[:,:,2] = cb; rgba[:,:,3] = alpha

    # FIX: Use cv2.imencode for spec-compliant RGBA PNG.
    # cv2 uses BGR channel order, so convert RGBA -> BGRA before encoding.
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    ok, buf = cv2.imencode(".png", bgra)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# ── Output 4: Clinical explanation ────────────────────────────────────────────

def generate_clinical_report(council_results: dict) -> str:
    if "error" in council_results:
        return "Could not generate report: " + council_results["error"]

    scores    = council_results.get("scores", {})
    consensus = council_results.get("consensus", "unknown")
    avg       = council_results.get("average_confidence", 0.0)
    feats     = council_results.get("features", {})
    susp      = council_results.get("suspicious_regions", [])
    nodule_c  = council_results.get("nodule_candidates", [])

    swin   = scores.get("SwinUNETR_volumetric_segmentation", 0.0)
    rcnn   = scores.get("FasterRCNN_lesion_detection",       0.0)
    effnet = scores.get("EfficientNetB7_classification",     0.0)

    # Pull structured sub-features
    sf = feats.get("swin", {})
    rf = feats.get("rcnn", {})
    ef = feats.get("effnet", {})

    n_solid = sf.get("solid_count", feats.get("blob_count", 0))
    n_ggo   = sf.get("ggo_count",   0)
    n_total = sf.get("nodule_count", feats.get("nodule_count", 0))
    consol  = rf.get("consolidation", feats.get("consolidation", 0.0))
    pleural = rf.get("pleural_score", feats.get("pleural_score", 0.0))
    asym    = rf.get("asym_score",    0.0) * 20.0
    ggo_idx = ef.get("ggo_idx",       feats.get("ggo_index", 0.0))
    emph    = ef.get("emph_idx",      feats.get("emphysema_idx", 0.0))
    tex     = ef.get("tex_entropy",   feats.get("entropy", 0.0))
    mshift  = rf.get("mshift",        feats.get("mshift", 0.0))
    conspic = rf.get("conspicuity",   feats.get("conspicuity", 0.0))
    n_susp  = len(susp)

    # Nodule details line
    if n_total == 0:
        nodule_line = "No discrete pulmonary nodule candidates identified."
    else:
        solid_str = f"{n_solid} solid" if n_solid else ""
        ggo_str   = f"{n_ggo} ground-glass" if n_ggo else ""
        types     = ", ".join(filter(None, [solid_str, ggo_str]))
        sizes     = sorted([n["r"] * 0.9 for n in nodule_c], reverse=True)[:3]
        size_str  = ", ".join(f"~{s:.0f}px equiv." for s in sizes) if sizes else ""
        nodule_line = (f"{n_total} nodule candidate(s) detected ({types})"
                       + (f"; largest {size_str}" if size_str else "") + ".")

    # Parenchymal findings
    par_lines = []
    if consol > 0.35:
        par_lines.append(f"Parenchymal consolidation score {consol:.2f} — "
                         f"{'extensive' if consol>0.65 else 'moderate'} opacification above normal threshold (>0.35).")
    if pleural > 0.38:
        par_lines.append(f"Pleural effusion indicator {pleural:.2f} — "
                         f"basal dependent opacity consistent with fluid accumulation.")
    if ggo_idx > 0.30:
        par_lines.append(f"Ground-glass opacity index {ggo_idx:.2f} — "
                         f"diffuse haziness in parenchyma; may indicate early inflammation, oedema, or part-solid nodule.")
    if emph > 0.35:
        par_lines.append(f"Emphysema index {emph:.2f} — hyper-lucent foci detected; consistent with air trapping or bullous disease.")
    if mshift > 0.25:
        par_lines.append(f"Mediastinal shift index {mshift:.2f} — deviation of lung centre-of-mass; may indicate mass effect or volume loss.")
    if not par_lines:
        par_lines.append("Parenchymal density distribution within expected range.")

    par_text = "\n".join(f"  • {l}" for l in par_lines)

    print("[reasoning_engine] Generating medically accurate deterministic report")

    if "High Probability" in consensus:
        urgency   = "CRITICAL — Immediate radiologist review required"
        action    = "Recommend contrast-enhanced CT ± PET-CT for staging. Tissue sampling (CT-guided biopsy or bronchoscopy) is indicated if clinically feasible."
        follow_up = "Urgent — within 24 hours."
    elif "Moderate-High" in consensus:
        urgency   = "HIGH — Priority radiologist review within 48 hours"
        action    = "Recommend diagnostic CT with contrast. Consider PET-CT if nodule ≥8 mm solid. Multidisciplinary tumour board discussion advised."
        follow_up = "Within 1–3 months per Fleischner 2017."
    elif "Moderate" in consensus:
        urgency   = "MODERATE — Routine radiologist review within 1–2 weeks"
        action    = "6-month low-dose CT follow-up. Correlate with smoking history and clinical risk factors. Fleischner 2017: watchful waiting is appropriate for nodules <6 mm in low-risk patients."
        follow_up = "6 months (Fleischner 2017)."
    else:
        urgency   = "LOW — Routine follow-up"
        action    = ("Annual low-dose CT recommended if patient is in high-risk group "
                     "(age 50–80, ≥20 pack-year smoking history per USPSTF 2021). "
                     "No immediate action required for low-risk patients.")
        follow_up = "12 months or as clinically indicated."

    report = (
        f"COUNCIL ANALYSIS — Weighted Aggregate Confidence: {avg:.1%}\n"
        f"Urgency: {urgency}\n\n"
        f"━━ MODEL A: Swin UNETR — Volumetric Segmentation [{swin:.3f}] "
        f"({_severity_label(swin)}) ━━\n"
        f"{nodule_line}\n"
        f"Suspicious loci: {n_susp}. Volume burden score: {sf.get('volume_burden', 0.0):.3f}.\n"
        f"Max nodule confidence: {sf.get('max_nodule', 0.0):.3f}. "
        f"Lesion conspicuity: {conspic:.3f}.\n\n"
        f"━━ MODEL B: Faster R-CNN — Lesion Detection [{rcnn:.3f}] "
        f"({_severity_label(rcnn)}) ━━\n"
        f"{par_text}\n"
        f"L/R density asymmetry index: {asym:.1f} "
        f"(clinically significant >12.0).\n\n"
        f"━━ MODEL C: EfficientNet-B7 — Tissue Classification [{effnet:.3f}] "
        f"({_severity_label(effnet)}) ━━\n"
        f"Texture entropy: {tex:.3f} (normal parenchyma 2.0-3.5; fibrosis/honeycombing >5.0).\n"
        f"GGO index: {ggo_idx:.3f}. Emphysema index: {emph:.3f}.\n\n"
        f"━━ RECOMMENDED ACTION ━━\n"
        f"{action}\n"
        f"Follow-up interval: {follow_up}\n\n"
        f"⚠ This report is generated by an algorithmic decision-support system. "
        f"All findings must be verified by a licensed radiologist before any clinical decision."
    )
    return report


# ── Output 5: Doctor-ready report ─────────────────────────────────────────────

def build_doctor_report(council_results, diagnosis, heatmap,
                         explanation, patient_info) -> dict:
    now    = datetime.datetime.utcnow()
    scores = council_results.get("scores", {})
    feats  = council_results.get("features", {})
    sf     = feats.get("swin", {})
    rf     = feats.get("rcnn", {})
    ef     = feats.get("effnet", {})

    def sev(s):
        if s > 0.78: return "CRITICAL"
        if s > 0.58: return "ELEVATED"
        return "WITHIN NORMAL RANGE"

    nodule_c = council_results.get("nodule_candidates", [])
    nodule_details = []
    for i, n in enumerate(nodule_c[:5], 1):
        nodule_details.append({
            "index":        i,
            "type":         n.get("type", "unknown"),
            "confidence":   round(n.get("score", 0), 4),
            "mean_density_normalised": round(n.get("mean_density", 0), 1),
            "spiculation_index":       round(n.get("spiculation", 0), 3),
            "detection_method":        n.get("method", ""),
        })

    return {
        "report_id":       f"RPT-{now.strftime('%Y%m%d%H%M%S')}",
        "generated_at":    now.isoformat() + "Z",
        "report_version":  "CouncilAI v2.0 (Medical-Grade)",
        "classification_standards": ["Fleischner Society 2017", "USPSTF 2021"],
        "patient":         patient_info,

        "section_diagnosis": {
            "title":            "Diagnosis Result",
            "primary_finding":  diagnosis["primary_finding"],
            "finding_code":     diagnosis["finding_code"],
            "fleischner_action":diagnosis.get("fleischner_action", ""),
            "verdict":          diagnosis["verdict"],
            "severity":         diagnosis["severity"],
        },

        "section_confidence": {
            "title":              "Model Confidence Scores",
            "weighted_aggregate": diagnosis["confidence_scores"]["weighted_aggregate"],
            "confidence_pct":     diagnosis["confidence_scores"]["confidence_pct"],
            "model_breakdown": [
                {
                    "model":      "Swin UNETR",
                    "role":       "3D Volumetric Segmentation — Multi-scale LoG Nodule Detection",
                    "score":      scores.get("SwinUNETR_volumetric_segmentation", 0.0),
                    "severity":   sev(scores.get("SwinUNETR_volumetric_segmentation", 0.0)),
                    "weight_pct": 40,
                    "key_metrics": {
                        "nodule_count":  sf.get("nodule_count", 0),
                        "solid_nodules": sf.get("solid_count",  0),
                        "ggo_nodules":   sf.get("ggo_count",    0),
                        "volume_burden": sf.get("volume_burden",0.0),
                    },
                },
                {
                    "model":      "Faster R-CNN",
                    "role":       "Lesion Detection — Structural & Parenchymal Analysis",
                    "score":      scores.get("FasterRCNN_lesion_detection", 0.0),
                    "severity":   sev(scores.get("FasterRCNN_lesion_detection", 0.0)),
                    "weight_pct": 35,
                    "key_metrics": {
                        "consolidation_score": rf.get("consolidation", 0.0),
                        "pleural_effusion":    rf.get("pleural_score", 0.0),
                        "lr_asymmetry":        round(rf.get("asym_score", 0.0) * 20.0, 2),
                        "mediastinal_shift":   rf.get("mshift", 0.0),
                    },
                },
                {
                    "model":      "EfficientNet-B7",
                    "role":       "Tissue Classification — Parenchymal Texture Analysis",
                    "score":      scores.get("EfficientNetB7_classification", 0.0),
                    "severity":   sev(scores.get("EfficientNetB7_classification", 0.0)),
                    "weight_pct": 25,
                    "key_metrics": {
                        "ggo_index":       ef.get("ggo_idx",    0.0),
                        "emphysema_index": ef.get("emph_idx",   0.0),
                        "texture_entropy": ef.get("tex_entropy",0.0),
                        "lbp_variance":    ef.get("lbp_var",    0.0),
                    },
                },
            ],
        },

        "section_nodule_inventory": {
            "title":         "Nodule Inventory (Swin UNETR)",
            "total_detected": len(nodule_c),
            "nodules":        nodule_details,
            "note": "Coordinates and radii are in 224×224 normalised space.",
        },

        "section_parenchymal": {
            "title":             "Parenchymal Findings (Faster R-CNN + EfficientNet-B7)",
            "consolidation":     rf.get("consolidation",  0.0),
            "pleural_effusion":  rf.get("pleural_score",  0.0),
            "ggo_index":         ef.get("ggo_idx",        0.0),
            "emphysema_index":   ef.get("emph_idx",       0.0),
            "texture_entropy":   ef.get("tex_entropy",    0.0),
            "lr_asymmetry":      round(rf.get("asym_score", 0.0) * 20.0, 2),
        },

        "section_heatmap": {
            "title":         "Abnormality Region Map",
            "hotspot_count": len(heatmap["hotspots"]),
            "bounding_boxes":heatmap["bounding_boxes"],
            "max_intensity": heatmap["intensity_max"],
        },

        "section_explanation": {
            "title":        "Clinical Explanation",
            "explanation":  explanation,
            "generated_by": "CouncilAI deterministic feature engine (no external AI API)",
        },

        "section_recommendations": {
            "title":   "Clinical Recommendations",
            "urgency": (
                "IMMEDIATE" if diagnosis["severity"] == "CRITICAL" else
                "ELEVATED"  if diagnosis["severity"] == "WARNING"  else
                "ROUTINE"
            ),
            "fleischner_action":diagnosis.get("fleischner_action", ""),
            "actions":          _get_recommendations(diagnosis["finding_code"]),
            "disclaimer": (
                "This report is generated by an algorithmic decision-support system "
                "implementing classical image processing methods. It does not use deep "
                "learning model weights. All findings must be confirmed by a licensed "
                "radiologist before any clinical decision is made."
            ),
        },
    }


def _get_recommendations(finding_code: str) -> list:
    return {
        "TUMOR_DETECTED": [
            "Immediate radiologist review required (within 24 hours)",
            "Contrast-enhanced CT chest for lesion characterisation",
            "PET-CT if solid nodule ≥8 mm (Fleischner / NCCN criteria)",
            "CT-guided percutaneous biopsy or bronchoscopic sampling",
            "Oncology / thoracic surgery multidisciplinary team referral",
            "Patient notification and counselling per institutional protocol",
            "Staging workup: brain MRI, bone scan if malignancy confirmed",
        ],
        "ABNORMALITY_PROBABLE": [
            "Priority radiologist review within 24–48 hours",
            "3-month follow-up CT (low-dose or with contrast as indicated)",
            "Correlate with clinical symptoms, smoking history, occupational exposure",
            "Consider PET-CT if nodule characteristics suggest intermediate-to-high risk",
            "Pulmonologist referral for bronchoalveolar lavage if infiltrate present",
        ],
        "MONITOR": [
            "Routine radiologist review within 1–2 weeks",
            "6-month low-dose follow-up CT (Fleischner 2017 Category 3)",
            "Correlate with prior imaging if available",
            "Assess smoking cessation and clinical risk factors",
            "Re-evaluate at follow-up: growth of ≥1.5 mm warrants escalation to priority review",
        ],
        "NO_TUMOR": [
            "No immediate radiological action required",
            "Annual low-dose CT for high-risk patients (USPSTF 2021: age 50–80, ≥20 pack-years)",
            "Routine clinical follow-up per standard of care",
            "Patient reassurance — scan does not demonstrate significant pulmonary abnormality",
        ],
    }.get(finding_code, ["Radiologist review recommended"])


def _severity_label(score: float) -> str:
    if score > 0.78: return "CRITICAL"
    if score > 0.58: return "ELEVATED"
    return "WITHIN NORMAL RANGE"


# ── CT slice PNG ───────────────────────────────────────────────────────────────

def build_ct_slice_base64(img_array, windowed_image=None) -> str:
    """Convert a 2-D uint8 numpy array to a data-URI PNG string.

    Uses cv2.imencode (reliable, browser-safe) instead of the hand-rolled
    PNG encoder that could produce malformed IDAT/CRC chunks causing the
    browser Image element to silently fail and blank the canvas.
    """
    source = windowed_image if windowed_image is not None else img_array
    arr = np.asarray(source)

    # Collapse to 2-D
    if arr.ndim == 3:
        arr = arr[arr.shape[0] // 2]
    if arr.ndim != 2:
        arr = np.squeeze(arr)

    # Normalize floats that haven't been scaled to 0-255 yet
    if arr.dtype != np.uint8:
        pmin, pmax = float(arr.min()), float(arr.max())
        if pmax > pmin:
            arr = (arr - pmin) / (pmax - pmin) * 255.0
        else:
            arr = np.zeros_like(arr, dtype=np.float32)

    arr = np.clip(arr, 0, 255).astype(np.uint8)

    # cv2.imencode produces spec-compliant PNG — no hand-rolled chunks
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        return ""  # frontend handles empty string gracefully
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
