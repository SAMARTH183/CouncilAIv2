import pydicom
import numpy as np
import cv2


def load_and_preprocess_dicom(file_path: str, preloaded_ds=None):
    """
    Load a CT DICOM file and return a normalised 224x224 uint8 array
    plus the raw 2D pixel slice (for HU windowing in ct_module).

    Args:
        file_path:    Path to the .dcm file (used as fallback if preloaded_ds is None).
        preloaded_ds: Already-loaded pydicom Dataset (avoids re-reading from disk).

    Returns:
        (np.ndarray 224x224 uint8, np.ndarray raw_slice_2d float32)
        or (None, None) on failure.
    """
    try:
        ds = preloaded_ds if preloaded_ds is not None else pydicom.dcmread(file_path)
        try:
            pixel_array = ds.pixel_array
        except Exception as px_err:
            msg = str(px_err)
            if any(k in msg.lower() for k in ("decompress", "codec", "transfer syntax", "handler")):
                print(f"[dicom_handler] Compressed DICOM – install pylibjpeg: {px_err}")
            else:
                print(f"[dicom_handler] pixel_array failed: {px_err}")
            return None, None

        print(f"[dicom_handler] shape={pixel_array.shape}  dtype={pixel_array.dtype}")

        if pixel_array.ndim == 3:
            mid = pixel_array.shape[0] // 2
            print(f"[dicom_handler] 3D volume detected, using slice {mid}/{pixel_array.shape[0]}")
            slice_2d = pixel_array[mid].astype(np.float32)
        elif pixel_array.ndim == 2:
            slice_2d = pixel_array.astype(np.float32)
        else:
            slice_2d = np.squeeze(pixel_array).astype(np.float32)

        raw_slice = slice_2d.copy()  # preserve for HU windowing

        pmin = slice_2d.min()
        pmax = slice_2d.max()

        if pmax == pmin:
            print("[dicom_handler] WARNING: blank slice – all pixels same value")
            normalized = np.zeros((224, 224), dtype=np.uint8)
        else:
            normalized = ((slice_2d - pmin) / (pmax - pmin) * 255).astype(np.uint8)

        resized = cv2.resize(normalized, (224, 224))
        print(f"[dicom_handler] preprocessing done – output shape={resized.shape}")
        return resized, raw_slice

    except FileNotFoundError:
        print(f"[dicom_handler] file not found: {file_path}")
        return None, None
    except pydicom.errors.InvalidDicomError:
        print("[dicom_handler] not a valid DICOM file")
        return None, None
    except Exception as e:
        print(f"[dicom_handler] preprocessing failed: {e}")
        return None, None
