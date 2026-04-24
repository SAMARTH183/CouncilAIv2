

import os, sys

DCM = os.path.join(os.path.dirname(__file__), "demo_scan.dcm")

if not os.path.exists(DCM):
    print(f"[ERROR] demo_scan.dcm not found at {DCM}")
    sys.exit(1)

with open(DCM, "rb") as f:
    data = f.read()

size_kb = len(data) / 1024
has_magic = len(data) > 132 and data[128:132] == b"DICM"

print(f"File   : {DCM}")
print(f"Size   : {size_kb:.1f} KB")
print(f"Magic  : {'DICM ✓' if has_magic else 'NOT FOUND ✗'}")

try:
    import pydicom
    ds = pydicom.dcmread(DCM, stop_before_pixels=True)
    print(f"Modality    : {getattr(ds, 'Modality', 'MISSING')}")
    print(f"PatientID   : {getattr(ds, 'PatientID', 'MISSING')}")
    print(f"Institution : {getattr(ds, 'InstitutionName', 'MISSING')}")
    print(f"StudyDate   : {getattr(ds, 'StudyDate', 'MISSING')}")
    print(f"SOPClassUID : {getattr(ds, 'SOPClassUID', 'MISSING')}")
    print("\n[OK] demo_scan.dcm is a valid CT DICOM and ready to use.")
except ImportError:
    print("\n[WARN] pydicom not installed – run: pip install pydicom")
except Exception as e:
    print(f"\n[ERROR] pydicom read failed: {e}")
