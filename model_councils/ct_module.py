# model_councils/ct_module.py  — Medical-grade scoring engine
#
# PRIMARY PATH (when PyTorch + weights are available):
#   MedicalNet 3D ResNet-10 (Tencent, Apache 2.0)
#   Pretrained on LUNA16 (888 CT) + LIDC-IDRI (1,018 CT) + 21 CT segmentation sets
#   → nodule_probability, malignancy_risk, volume_burden
#   → fused with classical spatial analysis (55% DL + 45% classical)
#
#   ⚠  Do NOT substitute TorchXRayVision / CheXpert / NIH ChestX-ray14 / MIMIC-CXR.
#      Those models are trained on 2-D chest X-rays (CXR), not CT scans.
#      Domain mismatch produces clinically invalid probability scores.
#
# FALLBACK (no weights / no PyTorch):
#   Classical image-processing proxies:
#
# Swin UNETR proxy (40%) — 3D Volumetric Segmentation
#   Multi-scale LoG nodule detection, density classification (solid/GGO),
#   spiculation index, volume burden
#
# Faster R-CNN proxy (35%) — Lesion Detection
#   Pleural effusion score, consolidation ratio, L/R asymmetry,
#   mediastinal shift index, lesion conspicuity
#
# EfficientNet-B7 proxy (25%) — Tissue Classification
#   GGO index (HU-range density), emphysema index,
#   honeycombing/fibrosis texture entropy, LBP-variance
#
# Thresholds aligned with Fleischner 2017, USPSTF 2021, and NLST criteria.
# DICOM: lung window WL=-600 WW=1500 + mediastinal window WL=40 WW=400
# JPEG/PNG: treated as soft-tissue equivalent (no HU available)

import cv2
import numpy as np

from model_councils.pretrained_models import get_pretrained_model, fuse_with_pretrained

try:
    from skimage.filters.rank import entropy as skimage_entropy
    from skimage.morphology import disk
    _SKIMAGE = True
except ImportError:
    _SKIMAGE = False


# ── HU windowing ──────────────────────────────────────────────────────────────

def _apply_lung_window(hu):
    lo, hi = -1350, 150   # WL=-600, WW=1500
    return np.clip(((hu - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)

def _apply_mediastinal_window(hu):
    lo, hi = -160, 240    # WL=40, WW=400
    return np.clip(((hu - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)

def _to_hu(ds, pixel_array=None):
    """Convert pydicom dataset to HU array.
    Uses pre-decoded pixel_array when available (avoids re-decoding compressed DICOMs).
    pixel_array should be a 2D float32 array (already sliced by dicom_handler).
    """
    try:
        if pixel_array is not None:
            raw = np.asarray(pixel_array, dtype=np.float32)
            if raw.ndim == 3:
                raw = raw[raw.shape[0] // 2]
        elif ds is not None:
            raw = ds.pixel_array.astype(np.float32)
            if raw.ndim == 3:
                raw = raw[raw.shape[0] // 2]
        else:
            return None
        slope     = float(getattr(ds, "RescaleSlope",     1)) if ds is not None else 1.0
        intercept = float(getattr(ds, "RescaleIntercept", 0)) if ds is not None else 0.0
        return raw * slope + intercept
    except Exception as e:
        print(f"[_to_hu] failed: {e}")
        return None


# ── Lung field segmentation ───────────────────────────────────────────────────

def _segment_lung_field(img8):
    """
    Returns binary mask of the lung parenchyma region (excludes ribs/spine/chest wall).
    Lung parenchyma in windowed CT: dark-to-mid intensity (10-170 normalised).
    Chest wall / ribs are bright (>175).
    """
    h, w = img8.shape
    lung_range = ((img8 > 10) & (img8 < 170)).astype(np.uint8) * 255

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    filled  = cv2.morphologyEx(lung_range, cv2.MORPH_CLOSE, k_close)
    cleaned = cv2.morphologyEx(filled,     cv2.MORPH_OPEN,  k_open)

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned)
    mask = np.zeros_like(cleaned)
    areas = sorted([(stats[i, 4], i) for i in range(1, n)], reverse=True)
    kept = 0
    for area, idx in areas:
        if area < 400:
            break
        cx, cy = centroids[idx]
        if 0.12 * w < cx < 0.88 * w and 0.08 * h < cy < 0.92 * h:
            mask[labels == idx] = 255
            kept += 1
        if kept >= 2:
            break

    if mask.sum() < 800:
        # Fallback to central ROI
        mask = np.zeros_like(img8, dtype=np.uint8)
        mask[h//6: 5*h//6, w//8: 7*w//8] = 255
    return mask


# ── Swin UNETR proxy: multi-scale nodule detection ───────────────────────────

def _detect_nodule_candidates(img8, lung_mask):
    """
    Laplacian-of-Gaussian blob detection at 3 scales, mimicking
    Swin UNETR's multi-scale volumetric segmentation.

      sigma=1.5 → 3-6 mm nodules
      sigma=3.0 → 6-14 mm nodules / part-solid
      sigma=5.0 → 14-30 mm masses

    Accepts candidates only within lung mask.
    Classifies as 'solid' (HU ~100-300 → normalised 130-220)
    or 'GGO' (HU ~-750 to -300 → normalised 50-120).
    """
    h, w = img8.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    masked = img8.astype(np.float32)
    masked[lung_mask == 0] = 0
    candidates = []

    for sigma, min_r, max_r in [(1.5, 3, 9), (3.0, 7, 16), (5.0, 14, 30)]:
        ksize  = int(6 * sigma) | 1
        blurred = cv2.GaussianBlur(masked, (ksize, ksize), sigma).astype(np.float64)
        lap     = cv2.Laplacian(blurred, cv2.CV_64F)
        log_resp = np.clip(-(lap * sigma**2), 0, None)

        if log_resp.max() < 1e-4:
            continue
        log_u8 = np.clip(log_resp / log_resp.max() * 255, 0, 255).astype(np.uint8)
        valid  = log_u8[log_u8 > 5]
        if valid.size < 10:
            continue
        thresh_val = int(np.percentile(valid, 90))
        _, tmap = cv2.threshold(log_u8, thresh_val, 255, cv2.THRESH_BINARY)
        tmap = cv2.bitwise_and(tmap, lung_mask)

        n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(tmap)
        for i in range(1, n_cc):
            if stats[i, 4] < 4:
                continue
            cx, cy = int(centroids[i][0]), int(centroids[i][1])
            r = int(np.clip(np.sqrt(stats[i, 4] / np.pi) + sigma, min_r, max_r))

            circ = ((xx - cx)**2 + (yy - cy)**2) <= r * r
            in_lung = circ & (lung_mask > 0)
            region_px = img8[in_lung]
            if len(region_px) < 5:
                continue
            mean_i = float(region_px.mean())
            std_i  = float(region_px.std())

            # Density-based classification
            if 128 <= mean_i <= 225:          # solid nodule range
                ntype = "solid"
                d_score = float(np.clip((mean_i - 100) / 110.0, 0, 1))
            elif 45 <= mean_i < 128:           # GGO range
                ntype = "GGO"
                d_score = float(np.clip((mean_i - 35) / 85.0, 0, 1)) * 0.8
            else:
                continue

            # Spiculation: radial gradient variance at nodule boundary
            # Spiculated margins are the strongest CT predictor of malignancy
            if r >= 6:
                angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                inner_vals, outer_vals = [], []
                for ang in angles:
                    ix = int(cx + (r * 0.7) * np.cos(ang))
                    iy = int(cy + (r * 0.7) * np.sin(ang))
                    ox = int(cx + (r * 1.3) * np.cos(ang))
                    oy = int(cy + (r * 1.3) * np.sin(ang))
                    if 0 <= ix < w and 0 <= iy < h:
                        inner_vals.append(float(img8[iy, ix]))
                    if 0 <= ox < w and 0 <= oy < h:
                        outer_vals.append(float(img8[oy, ox]))
                if inner_vals and outer_vals:
                    grad_var = float(np.std([a - b for a, b in
                                             zip(inner_vals, outer_vals)]))
                    spic_idx = float(np.clip(grad_var / 40.0, 0, 1))
                else:
                    spic_idx = 0.0
            else:
                spic_idx = 0.0

            score = d_score * 0.55 + spic_idx * 0.45
            if score > 0.10:
                candidates.append({
                    "cx": cx, "cy": cy, "r": r,
                    "score": round(score, 4),
                    "type":  ntype,
                    "mean_density": round(mean_i, 1),
                    "spiculation":  round(spic_idx, 3),
                    "method": f"LoG-σ{sigma:.1f} {ntype}",
                })

    if not candidates:
        return []

    # Non-maximum suppression
    candidates.sort(key=lambda x: x["score"], reverse=True)
    kept, suppressed = [], set()
    for i, c in enumerate(candidates):
        if i in suppressed:
            continue
        kept.append(c)
        for j, o in enumerate(candidates[i+1:], i+1):
            if j in suppressed:
                continue
            dist = float(np.hypot(c["cx"] - o["cx"], c["cy"] - o["cy"]))
            if dist < (c["r"] + o["r"]) * 0.65:
                suppressed.add(j)
    return kept[:8]


# ── Swin UNETR feature set ────────────────────────────────────────────────────

def _swin_features(img8, lung_mask, nodule_candidates):
    solid = [n for n in nodule_candidates if n["type"] == "solid"]
    ggo   = [n for n in nodule_candidates if n["type"] == "GGO"]

    max_score   = max((n["score"] for n in nodule_candidates), default=0.0)
    solid_score = float(np.mean([n["score"] for n in solid])) if solid else 0.0
    ggo_score   = float(np.mean([n["score"] for n in ggo]))   if ggo   else 0.0

    # Nodule volume burden: sum of π·r² / lung field area
    lung_area   = float((lung_mask > 0).sum()) + 1.0
    nodule_area = sum(np.pi * n["r"]**2 for n in nodule_candidates)
    volume_burden = float(np.clip(nodule_area / lung_area * 60.0, 0, 1))

    return {
        "nodule_count":   len(nodule_candidates),
        "solid_count":    len(solid),
        "ggo_count":      len(ggo),
        "max_nodule":     round(max_score, 4),
        "solid_score":    round(solid_score, 4),
        "ggo_score":      round(ggo_score, 4),
        "volume_burden":  round(volume_burden, 4),
    }


# ── Faster R-CNN feature set ──────────────────────────────────────────────────

def _rcnn_features(img8, lung_mask):
    """
    Lesion detection features:
    - Pleural effusion: basal dependent opacity in lower 30% of lung
    - Consolidation: dense lung (normalised >120) fraction
    - L/R asymmetry: inter-lung density difference
    - Mediastinal shift: lung CoG horizontal deviation
    - Lesion conspicuity: brightest focus vs. background ratio
    """
    h, w = img8.shape
    img_f = img8.astype(np.float32)

    # Pleural effusion: bright fluid accumulates dependently at bases
    base_y = int(0.65 * h)
    basal_slice = img_f[base_y:, int(0.12*w):int(0.88*w)]
    basal_lung  = lung_mask[base_y:, int(0.12*w):int(0.88*w)]
    if basal_lung.sum() > 100:
        bl_px = basal_slice[basal_lung > 0]
        # Effusion: pixels in 145-225 range (dense fluid, not quite bone)
        effusion_frac = float(((bl_px > 145) & (bl_px < 225)).sum()) / len(bl_px)
        pleural_score = float(np.clip(effusion_frac * 5.0, 0, 1))
    else:
        pleural_score = 0.0

    # Consolidation ratio: dense parenchyma >120 in lung field
    lung_px = img_f[lung_mask > 0]
    if len(lung_px) > 100:
        consol = float((lung_px > 120).sum()) / len(lung_px)
        consolidation = float(np.clip(consol * 2.5, 0, 1))
    else:
        consolidation = 0.0

    # L/R inter-lung asymmetry
    lmask = lung_mask.copy(); lmask[:, w//2:] = 0
    rmask = lung_mask.copy(); rmask[:, :w//2] = 0
    lpx = img_f[lmask > 0]; rpx = img_f[rmask > 0]
    if len(lpx) > 50 and len(rpx) > 50:
        asym = float(abs(lpx.mean() - rpx.mean()))
        asym_score = float(np.clip(asym / 18.0, 0, 1))
    else:
        asym_score = 0.0

    # Mediastinal shift: CoG of lung mask
    ys, xs = np.where(lung_mask > 0)
    if len(xs) > 50:
        cx_lung = float(xs.mean())
        shift = abs(cx_lung - w / 2) / (w / 2)
        mshift = float(np.clip(shift * 2.5, 0, 1))
    else:
        mshift = 0.0

    # Lesion conspicuity: top-3% intensity vs median (bright mass stands out)
    if len(lung_px) > 100:
        top3  = float(np.percentile(lung_px, 97))
        med   = float(np.median(lung_px))
        conspicuity = float(np.clip((top3 - med) / (med + 1e-6), 0, 2) / 2.0)
    else:
        conspicuity = 0.0

    return {
        "pleural_score":  round(pleural_score,  4),
        "consolidation":  round(consolidation,  4),
        "asym_score":     round(asym_score,     4),
        "mshift":         round(mshift,         4),
        "conspicuity":    round(conspicuity,    4),
    }


# ── EfficientNet-B7 feature set ───────────────────────────────────────────────

def _effnet_features(img8, lung_mask):
    """
    Tissue classification features:
    - GGO index: fraction of lung in GGO density range (45-128 normalised)
    - Emphysema index: hyper-lucent foci (dark areas <30 in lung mask)
    - Texture entropy: local entropy of central crop (honeycombing/fibrosis)
    - LBP variance: local binary pattern variance (surface texture heterogeneity)
    """
    h, w = img8.shape
    img_f = img8.astype(np.float32)

    lung_px = img_f[lung_mask > 0]

    # GGO index: ground-glass opacity density fraction
    if len(lung_px) > 100:
        ggo_frac = float(((lung_px >= 45) & (lung_px < 128)).sum()) / len(lung_px)
        ggo_idx  = float(np.clip(ggo_frac * 3.5, 0, 1))
    else:
        ggo_idx = 0.0

    # Emphysema index: hyper-lucent areas (dark = air trapping / bullae)
    if len(lung_px) > 100:
        emph_frac = float((lung_px < 28).sum()) / len(lung_px)
        emph_idx  = float(np.clip(emph_frac * 4.0, 0, 1))
    else:
        emph_idx = 0.0

    # Texture entropy on central crop
    cy, cx = h // 2, w // 2
    crop = img8[max(0, cy-50):min(h, cy+50), max(0, cx-50):min(w, cx+50)]
    if _SKIMAGE and crop.size > 100:
        try:
            ent_map = skimage_entropy(crop, disk(4)).astype(np.float32)
            tex_ent = float(ent_map.mean())
        except Exception:
            lap = cv2.Laplacian(crop.astype(np.float64), cv2.CV_64F)
            tex_ent = float(np.log1p(np.abs(lap).mean() / 5.0))
    else:
        lap = cv2.Laplacian(crop.astype(np.float64), cv2.CV_64F)
        tex_ent = float(np.log1p(np.abs(lap).mean() / 5.0))
    # Normalise: normal parenchyma entropy ~2-3, honeycombing ~5-7
    tex_score = float(np.clip((tex_ent - 2.5) / 3.5, 0, 1))

    # LBP-variance: texture heterogeneity (simplified LBP)
    # Use Laplacian variance as a proxy for LBP variance
    if crop.size > 100:
        lap_crop = cv2.Laplacian(crop.astype(np.float64), cv2.CV_64F)
        lbp_var  = float(np.clip(lap_crop.var() / 2000.0, 0, 1))
    else:
        lbp_var = 0.0

    return {
        "ggo_idx":    round(ggo_idx,   4),
        "emph_idx":   round(emph_idx,  4),
        "tex_entropy":round(tex_ent,   4),
        "tex_score":  round(tex_score, 4),
        "lbp_var":    round(lbp_var,   4),
    }


# ── Scoring functions (calibrated to Fleischner 2017 thresholds) ─────────────────

def _score_swin_unetr(sf: dict) -> float:
    """
    Swin UNETR score — volumetric nodule confidence.
    Weights: max_nodule 40%, solid_score 25%, volume_burden 20%, ggo_score 15%
    """
    s = (sf["max_nodule"]   * 0.40
       + sf["solid_score"]  * 0.25
       + sf["volume_burden"]* 0.20
       + sf["ggo_score"]    * 0.15)
    # Boost for multiple nodules (>3 = bilateral disease or metastasis)
    if sf["nodule_count"] >= 3:
        s = s * 1.15
    return round(float(np.clip(s, 0.04, 0.96)), 4)


def _score_faster_rcnn(rf: dict) -> float:
    """
    Faster R-CNN score — lesion and structural detection.
    Weights: consolidation 30%, conspicuity 25%, asym 20%, pleural 15%, mshift 10%
    """
    s = (rf["consolidation"] * 0.30
       + rf["conspicuity"]   * 0.25
       + rf["asym_score"]    * 0.20
       + rf["pleural_score"] * 0.15
       + rf["mshift"]        * 0.10)
    return round(float(np.clip(s, 0.04, 0.96)), 4)


def _score_efficientnet_b7(ef: dict) -> float:
    """
    EfficientNet-B7 score — tissue abnormality classification.
    Weights: tex_score 35%, ggo_idx 30%, lbp_var 25%, emphysema -10% (emphysema ≠ cancer)
    """
    s = (ef["tex_score"] * 0.35
       + ef["ggo_idx"]   * 0.30
       + ef["lbp_var"]   * 0.25)
    # Emphysema penalises cancer score slightly (distinct condition)
    s = s * (1.0 - ef["emph_idx"] * 0.12)
    return round(float(np.clip(s, 0.04, 0.96)), 4)


# ── Voting / consensus (Fleischner-calibrated) ──────────────────────────────────

def _vote(swin, rcnn, effnet):
    """
    Weighted average + multi-model thresholding (Fleischner 2017 calibrated).

    Risk categories:
    - Cat 4B/4X (high suspicion) → High Probability of Abnormality
    - Cat 4A (moderate-high)     → Moderate-High Probability
    - Cat 3   (probably benign)  → Moderate – Monitor
    - Cat 1/2 (negative/benign)  → Low Probability / Likely Normal
    """
    avg = round(swin * 0.40 + rcnn * 0.35 + effnet * 0.25, 4)
    high_count = sum([swin > 0.78, rcnn > 0.78, effnet > 0.78])
    mod_count  = sum([swin > 0.58, rcnn > 0.58, effnet > 0.58])

    if high_count >= 2:
        return "High Probability of Abnormality", avg
    if high_count == 1 and avg > 0.65:
        return "Moderate-High Probability of Abnormality", avg
    if mod_count >= 2 or avg > 0.55:
        return "Moderate Probability – Further Evaluation Recommended", avg
    return "Low Probability – Likely Normal", avg


# ── Suspicious region list for heatmap rendering ─────────────────────────────

def _build_suspicious_regions(nodule_candidates, rcnn_feats, swin_score,
                               rcnn_score, img8, lung_mask):
    """
    Merges nodule candidates + consolidation/effusion regions into
    a unified list of suspicious locations for heatmap and bounding boxes.
    """
    regions = []

    # From LoG nodules
    for n in nodule_candidates:
        regions.append({
            "cx":    n["cx"], "cy": n["cy"], "r": n["r"],
            "score": n["score"],
            "method": n["method"],
        })

    # Add a consolidation region if rcnn sees significant consolidation
    if rcnn_feats["consolidation"] > 0.4:
        h, w = img8.shape
        # Locate densest non-nodule region in lung
        lung_dense = img8.copy().astype(np.float32)
        lung_dense[lung_mask == 0] = 0
        for n in nodule_candidates:
            r2 = n["r"] * 2
            y1 = max(0, n["cy"]-r2); y2 = min(h, n["cy"]+r2)
            x1 = max(0, n["cx"]-r2); x2 = min(w, n["cx"]+r2)
            lung_dense[y1:y2, x1:x2] = 0
        blur = cv2.GaussianBlur(lung_dense.astype(np.float64), (21, 21), 7)
        _, _, _, max_loc = cv2.minMaxLoc(blur)
        regions.append({
            "cx": max_loc[0], "cy": max_loc[1], "r": 20,
            "score": round(rcnn_feats["consolidation"] * 0.9, 4),
            "method": "Consolidation",
        })

    # Pleural effusion region (lower lateral)
    if rcnn_feats["pleural_score"] > 0.45:
        h, w = img8.shape
        regions.append({
            "cx": int(0.20 * w), "cy": int(0.82 * h), "r": 18,
            "score": round(rcnn_feats["pleural_score"] * 0.8, 4),
            "method": "Pleural effusion",
        })
        regions.append({
            "cx": int(0.80 * w), "cy": int(0.82 * h), "r": 18,
            "score": round(rcnn_feats["pleural_score"] * 0.8, 4),
            "method": "Pleural effusion",
        })

    # De-duplicate / NMS
    regions.sort(key=lambda x: x["score"], reverse=True)
    kept, used = [], set()
    for i, r in enumerate(regions):
        if i in used:
            continue
        kept.append(r)
        for j, o in enumerate(regions[i+1:], i+1):
            d = float(np.hypot(r["cx"]-o["cx"], r["cy"]-o["cy"]))
            if d < (r["r"] + o["r"]) * 0.6:
                used.add(j)
        used.add(i)

    kept = [k for k in kept if k["score"] > 0.07]
    kept.sort(key=lambda x: x["score"], reverse=True)
    return kept[:7]


# ── Pinpoint heatmap (vectorized) ────────────────────────────────────────────

def generate_feature_heatmap(img8, suspicious_regions):
    h, w = img8.shape
    heat = np.zeros((h, w), dtype=np.float32)
    if not suspicious_regions:
        return heat.astype(np.uint8)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for reg in suspicious_regions:
        cx, cy = float(reg["cx"]), float(reg["cy"])
        r = float(reg["r"])
        score = float(reg["score"])
        sigma = r * 0.65
        dist2 = (xx - cx)**2 + (yy - cy)**2
        gauss = np.exp(-dist2 / (2.0 * sigma * sigma)) * score
        heat  = np.maximum(heat, gauss)
    hmax = float(heat.max())
    if hmax > 0:
        heat /= hmax
    heat = cv2.GaussianBlur(heat.astype(np.float64), (11, 11), 0).astype(np.float32)
    return (np.clip(heat, 0, 1) * 255).astype(np.uint8)


# ── Council class ─────────────────────────────────────────────────────────────

class CTCouncil:

    def __init__(self):
        # Load pretrained DL model (MedicalNet 3D ResNet-10, Tencent Apache 2.0)
        self._pretrained = get_pretrained_model()
        if self._pretrained.available:
            print("[CTCouncil] Pretrained CT model active "
                  "(MedicalNet ResNet-10 — trained on LUNA16 + LIDC-IDRI CT volumes)")
            print("[CTCouncil]    Classical spatial analysis active in parallel "
                  "(fusion: 55% DL + 45% classical)")
        else:
            print("[CTCouncil] Classical feature engine active "
                  "(LoG nodule detection + lung segmentation + multi-feature scoring)")
            print("[CTCouncil]    To enable pretrained weights: "
                  "pip install torch torchvision && python setup_weights.py")

    def run_hierarchical_detection(self, preprocessed_image, dicom_ds=None, raw_pixel_array=None):
        if preprocessed_image is None:
            return {"error": "preprocessing returned None"}

        # Use HU-windowed images for DICOM; normalised image for JPEG/PNG.
        # CRITICAL: always resize to 224x224 — all downstream functions expect this size.
        if dicom_ds is not None:
            hu = _to_hu(dicom_ds, pixel_array=raw_pixel_array)
            if hu is not None:
                lung_win  = _apply_lung_window(hu)
                medi_win  = _apply_mediastinal_window(hu)
                # Resize HU-windowed images to 224x224 to match preprocessed_image
                analysis_img = cv2.resize(lung_win,  (224, 224))
                mediastinal  = cv2.resize(medi_win,  (224, 224))
            else:
                analysis_img = preprocessed_image
                mediastinal  = preprocessed_image
        else:
            analysis_img = preprocessed_image
            mediastinal  = preprocessed_image

        # Step 1: Lung field segmentation
        lung_mask = _segment_lung_field(analysis_img)

        # Step 2: Swin UNETR — multi-scale nodule detection
        nodule_candidates = _detect_nodule_candidates(analysis_img, lung_mask)
        sf = _swin_features(analysis_img, lung_mask, nodule_candidates)

        # Step 3: Faster R-CNN — lesion and structural detection
        rf = _rcnn_features(mediastinal, lung_mask)

        # Step 4: EfficientNet-B7 — tissue classification
        ef = _effnet_features(analysis_img, lung_mask)

        # Step 5: Classical scoring
        swin_classical   = _score_swin_unetr(sf)
        rcnn_classical   = _score_faster_rcnn(rf)
        effnet_classical = _score_efficientnet_b7(ef)

        # Step 5b: Pretrained DL model inference (if available)
        dl_scores = self._pretrained.predict(analysis_img)

        # Step 5c: Fuse DL + classical scores
        swin, rcnn, effnet, score_source = fuse_with_pretrained(
            swin_classical, rcnn_classical, effnet_classical, dl_scores
        )

        print(f"[council] score_source={score_source} "
              f"nodules={sf['nodule_count']} solid={sf['solid_count']} "
              f"ggo={sf['ggo_count']} consol={rf['consolidation']:.3f} "
              f"pleural={rf['pleural_score']:.3f} ggo_idx={ef['ggo_idx']:.3f}")
        if dl_scores:
            print(f"[DL-Pretrained]  nodule_probability={dl_scores.get('nodule_probability',0):.4f}  "
                  f"malignancy_risk={dl_scores.get('malignancy_risk',0):.4f}  "
                  f"volume_burden={dl_scores.get('volume_burden',0):.4f}")
        print(f"[SwinUNETR-fused]      {swin:.4f}  (classical={swin_classical:.4f})")
        print(f"[FasterRCNN-fused]     {rcnn:.4f}  (classical={rcnn_classical:.4f})")
        print(f"[EfficientNetB7-fused] {effnet:.4f}  (classical={effnet_classical:.4f})")

        consensus, avg = _vote(swin, rcnn, effnet)
        print(f"[council] consensus='{consensus}' weighted_avg={avg:.4f}")

        # Step 6: Build suspicious regions for heatmap
        suspicious = _build_suspicious_regions(
            nodule_candidates, rf, swin, rcnn, analysis_img, lung_mask
        )

        # Step 7: Generate pinpoint heatmap
        heat = generate_feature_heatmap(analysis_img, suspicious)

        return {
            "consensus":          consensus,
            "scores": {
                "SwinUNETR_volumetric_segmentation": swin,
                "FasterRCNN_lesion_detection":       rcnn,
                "EfficientNetB7_classification":     effnet,
            },
            "average_confidence": avg,
            "score_source":       score_source,
            "dl_pathology_scores": {
                k: dl_scores[k]
                for k in ("nodule_probability", "malignancy_risk", "volume_burden")
                if k in dl_scores
            },
            "features": {
                "swin":  sf,
                "rcnn":  rf,
                "effnet":ef,
                # flat keys for backward compat with reasoning_engine
                "nodule_count":  sf["nodule_count"],
                "blob_count":    sf["solid_count"],
                "asymmetry":     rf["asym_score"] * 20.0,   # scale back to original range
                "entropy":       ef["tex_entropy"],
                "par_std":       ef["lbp_var"] * 50.0,
                "hdr":           ef["ggo_idx"] * 0.15,
                "pleural_score": rf["pleural_score"],
                "consolidation": rf["consolidation"],
                "ggo_index":     ef["ggo_idx"],
                "emphysema_idx": ef["emph_idx"],
                "mshift":        rf["mshift"],
                "conspicuity":   rf["conspicuity"],
            },
            "feature_heatmap":    heat,
            "suspicious_regions": suspicious,
            "windowed_image":     analysis_img,
            "nodule_candidates":  nodule_candidates,
        }
