

import io
import struct

import cv2
import numpy as np



# JPEG: starts with FF D8 FF
JPEG_MAGIC = b"\xff\xd8\xff"

# PNG: starts with 89 50 4E 47 0D 0A 1A 0A  (‌\x89PNG\r\n\x1a\n)
PNG_MAGIC  = b"\x89PNG\r\n\x1a\n"




def detect_image_type(file_bytes: bytes) -> str | None:
    """
    Inspect the first 8 bytes and return 'jpeg', 'png', or None.

    This intentionally ignores the filename/extension so that a student
    who accidentally saves a JPEG as .png (or uploads without an
    extension) still gets the right answer.
    """
    if len(file_bytes) >= 3 and file_bytes[:3] == JPEG_MAGIC:
        return "jpeg"
    if len(file_bytes) >= 8 and file_bytes[:8] == PNG_MAGIC:
        return "png"
    return None


def load_and_preprocess_image(file_bytes: bytes) -> np.ndarray | None:
    """
    Decode a JPEG or PNG from raw bytes and return a 224×224 uint8 array,
    identical in shape/dtype to what dicom_handler produces.

    Grayscale images are kept grayscale.
    Colour images are converted to grayscale (luminance).
    Alpha channel (RGBA/LA) is dropped before conversion.

    Returns None on any failure.
    """
    try:
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)

        if img is None:
            print("[image_handler] cv2.imdecode returned None – corrupt image?")
            return None

        print(f"[image_handler] decoded shape={img.shape}  dtype={img.dtype}")

        # ── normalise channels ────────────────────────────────────────────────
        if img.ndim == 2:
            # Already grayscale
            gray = img
        elif img.ndim == 3:
            channels = img.shape[2]
            if channels == 4:
                # RGBA → RGB → gray
                rgb  = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                gray = cv2.cvtColor(rgb,  cv2.COLOR_BGR2GRAY)
            elif channels == 3:
                # BGR → gray
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            elif channels == 2:
                # LA (luminance + alpha) → take only luminance
                gray = img[:, :, 0]
            else:
                gray = img[:, :, 0]
        else:
            print(f"[image_handler] unexpected ndim={img.ndim}")
            return None

        # ── normalise to uint8 0-255 ──────────────────────────────────────────
        gray = gray.astype(np.float32)
        pmin, pmax = gray.min(), gray.max()
        if pmax == pmin:
            print("[image_handler] WARNING: blank image – all pixels same value")
            normalized = np.zeros((224, 224), dtype=np.uint8)
        else:
            normalized = ((gray - pmin) / (pmax - pmin) * 255).astype(np.uint8)

        # ── resize to 224×224 ─────────────────────────────────────────────────
        resized = cv2.resize(normalized, (224, 224))
        print(f"[image_handler] preprocessing done – output shape={resized.shape}")
        return resized

    except Exception as exc:
        print(f"[image_handler] failed: {exc}")
        return None


def image_type_label(image_type: str) -> str:
    """Return a human-readable label for the detected image type."""
    return {"jpeg": "JPEG", "png": "PNG"}.get(image_type, image_type.upper())
