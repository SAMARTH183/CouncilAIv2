

import sys, os, urllib.request, hashlib

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "model_councils", "weights")

# MedicalNet GitHub releases
WEIGHTS = [
    {
        "name":   "resnet_10_23dataset.pth",
        "url":    "https://github.com/Tencent/MedicalNet/releases/download/v1.0/resnet_10_23dataset.pth",
        "size_mb": 47,
        "desc":   "ResNet-10 pretrained on 23 CT datasets including LUNA16 + LIDC-IDRI",
    },
]

def check_torch():
    try:
        import torch
        print(f"[OK] PyTorch {torch.__version__}")
        return True
    except ImportError:
        print("[FAIL] PyTorch not installed. Run: pip install torch torchvision")
        return False

def download(entry):
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    out_path = os.path.join(WEIGHTS_DIR, entry["name"])
    if os.path.exists(out_path):
        print(f"[SKIP] {entry['name']} already exists at {out_path}")
        return True
    print(f"\nDownloading {entry['name']}  (~{entry['size_mb']} MB)...")
    print(f"  Source: {entry['url']}")
    print(f"  Dest:   {out_path}")
    try:
        def progress(count, block_size, total_size):
            pct = count * block_size * 100 // total_size if total_size > 0 else 0
            print(f"\r  Progress: {min(pct,100):3d}%", end="", flush=True)
        urllib.request.urlretrieve(entry["url"], out_path, progress)
        print(f"\n[OK] Saved to {out_path}")
        return True
    except Exception as e:
        print(f"\n[FAIL] Download failed: {e}")
        print("  Manual download:")
        print(f"    wget \"{entry['url']}\"")
        print(f"    mv {entry['name']} {WEIGHTS_DIR}/")
        return False

def verify(entry):
    """Quick sanity check — just verify the file loads as a torch checkpoint."""
    import torch
    path = os.path.join(WEIGHTS_DIR, entry["name"])
    if not os.path.exists(path):
        return False
    try:
        state = torch.load(path, map_location="cpu")
        if isinstance(state, dict):
            keys = list(state.get("state_dict", state).keys())
        else:
            keys = []
        print(f"[OK] Verified {entry['name']}  ({len(keys)} weight tensors)")
        return True
    except Exception as e:
        print(f"[FAIL] Verification failed: {e}")
        return False

print("=" * 60)
print("CouncilAI — CT Pretrained Weight Setup")
print("Model: MedicalNet ResNet-10 (CT scans, NOT X-ray)")
print("=" * 60)

print()
print("Verified CT training datasets (use these for fine-tuning — NOT X-ray datasets):")
try:
    from model_councils.pretrained_models import VERIFIED_CT_DATASETS
    for ds in VERIFIED_CT_DATASETS:
        tag = " [MedicalNet backbone]" if ds["used_by_medicalnet"] else ""
        print(f"  {ds['scans']:>6} CT  {ds['name']:<40} {ds['task'][:60]}{tag}")
except Exception:
    print("  LUNA16 (888) · LIDC-IDRI (1018) · NLST (26722) · MosMedData (1110) · RSNA2023 (1500) · COVID-19-CT (746)")
print()

if not check_torch():
    sys.exit(1)

success = True
for entry in WEIGHTS:
    if download(entry):
        verify(entry)
    else:
        success = False

print()
if success:
    print("Setup complete.")
    print("Start the server: python main.py")
    print("The CT model will load automatically on first request.")
else:
    print("Some downloads failed. See messages above for manual download instructions.")
    print("Without weights, CouncilAI uses the classical HU-based feature engine (still valid).")
