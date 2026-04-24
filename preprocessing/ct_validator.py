

import pydicom
from pydicom.errors import InvalidDicomError



ACCEPTED_MODALITIES = {"CT"}


KNOWN_REJECTED = {
    "MR":  "MRI (Magnetic Resonance Imaging)",
    "CR":  "X-Ray (Computed Radiography)",
    "DX":  "X-Ray (Digital Radiography)",
    "PT":  "PET scan (Positron Emission Tomography)",
    "NM":  "Nuclear Medicine scan",
    "US":  "Ultrasound",
    "MG":  "Mammography",
    "RF":  "Fluoroscopy",
    "XA":  "X-Ray Angiography",
    "ECG": "Electrocardiogram",
    "SR":  "Structured Report (not an image)",
    "PR":  "Presentation State (not an image)",
    "KO":  "Key Object Selection (not an image)",
}


CT_SOP_CLASSES = {
    "1.2.840.10008.5.1.4.1.1.2",    
    "1.2.840.10008.5.1.4.1.1.2.1",  
    "1.2.840.10008.5.1.4.1.1.2.2",  
}


def validate_ct_dicom(file_path: str) -> dict:
    """
    Opens a DICOM file and checks whether it is a CT scan.

    Reads the file ONCE with full pixel data so the loaded dataset
    can be reused by dicom_handler (avoids triple file-read).

    Returns:
        dict with keys:
          is_ct          (bool)   - True only if this is a real CT scan
          reason         (str)    - human-readable explanation
          modality_found (str)    - what Modality tag actually says
          tags           (dict)   - other useful DICOM tags for the response
          ds_full        (Dataset|None) - fully loaded pydicom dataset (reuse this!)
    """

   
    try:
        ds_full = pydicom.dcmread(file_path, stop_before_pixels=False)
    except InvalidDicomError as e:
        return {
            "is_ct":          False,
            "reason":         f"Not a valid DICOM file: {e}",
            "modality_found": "INVALID",
            "tags":           {},
            "ds_full":        None,
        }
    except Exception as e:
        return {
            "is_ct":          False,
            "reason":         f"Could not read DICOM file: {e}",
            "modality_found": "ERROR",
            "tags":           {},
            "ds_full":        None,
        }

    modality = str(getattr(ds_full, "Modality", "")).strip().upper()
    tags = _extract_tags(ds_full)

    print(f"[ct_validator] Modality='{modality}'  SOP='{tags.get('sop_class','?')}'")

    
    if not modality:
        return {
            "is_ct":          False,
            "reason":         "Modality tag is missing from this DICOM file. Cannot confirm it is a CT scan.",
            "modality_found": "MISSING",
            "tags":           tags,
            "ds_full":        None,
        }

    
    if modality not in ACCEPTED_MODALITIES:
        human_name = KNOWN_REJECTED.get(modality, f"'{modality}' scan")
        return {
            "is_ct":          False,
            "reason":         f"This is a {human_name}, not a CT scan.",
            "modality_found": modality,
            "tags":           tags,
            "ds_full":        None,
        }

    
    sop_class = str(getattr(ds_full, "SOPClassUID", "")).strip()
    if sop_class and sop_class not in CT_SOP_CLASSES:
        print(f"[ct_validator] WARN: SOP class {sop_class} not in standard CT list – continuing")


    has_pixels = hasattr(ds_full, "PixelData") and ds_full.PixelData is not None
    if not has_pixels:
        return {
            "is_ct":          False,
            "reason":         "DICOM file has Modality=CT but no pixel data found.",
            "modality_found": modality,
            "tags":           tags,
            "ds_full":        None,
        }


    return {
        "is_ct":          True,
        "reason":         "Valid CT scan DICOM confirmed.",
        "modality_found": modality,
        "tags":           tags,
        "ds_full":        ds_full,  
    }


def _extract_tags(ds) -> dict:
    """Pull out useful DICOM metadata tags for display in the API response."""

    def safe(attr, default="Unknown"):
        val = getattr(ds, attr, None)
        if val is None:
            return default
        val_str = str(val).strip()
        return val_str if val_str else default

    raw_date = safe("StudyDate", "")
    if len(raw_date) == 8 and raw_date.isdigit():
        study_date = f"{raw_date[6:8]}-{raw_date[4:6]}-{raw_date[0:4]}"
    else:
        study_date = raw_date or "Unknown"

    try:
        patient_name = str(ds.PatientName).strip() if hasattr(ds, "PatientName") else "Anonymous"
        if not patient_name:
            patient_name = "Anonymous"
    except Exception:
        patient_name = "Anonymous"

    return {
        "patient_id":      safe("PatientID",        "PT-UNKNOWN"),
        "patient_name":    patient_name,
        "study_date":      study_date,
        "modality":        safe("Modality",          "CT"),
        "body_part":       safe("BodyPartExamined",  "Unknown"),
        "institution":     safe("InstitutionName",   "Unknown"),
        "manufacturer":    safe("Manufacturer",      "Unknown"),
        "rows":            safe("Rows",              "Unknown"),
        "columns":         safe("Columns",           "Unknown"),
        "slice_thickness": safe("SliceThickness",    "Unknown"),
        "sop_class":       safe("SOPClassUID",       "Unknown"),
        "series_desc":     safe("SeriesDescription", "Unknown"),
    }
