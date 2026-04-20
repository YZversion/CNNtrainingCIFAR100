# -*- coding: utf-8 -*-
"""
Quick environment smoke-test for the CS541 CNN Challenge.
Run with:  ./python.sh test_env.py
"""
import sys, importlib, platform, io

# Force UTF-8 output so this script prints cleanly on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

REQUIRED = ["torch", "torchvision", "tqdm", "numpy", "pandas", "matplotlib", "huggingface_hub"]

print("=" * 55)
print("CS541 CNNchallenge - Environment Check")
print("=" * 55)
print(f"Python  : {sys.version}")
print(f"Platform: {platform.system()} {platform.release()}")
print()

# 1. Package imports
print("[ Packages ]")
all_ok = True
for pkg in REQUIRED:
    try:
        mod = importlib.import_module(pkg)
        ver = getattr(mod, "__version__", "?")
        print(f"  OK  {pkg} == {ver}")
    except ImportError as e:
        print(f"  FAIL {pkg}: {e}")
        all_ok = False

# 2. PyTorch basics
print()
print("[ PyTorch ]")
import torch
print(f"  torch          : {torch.__version__}")
print(f"  CUDA available : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU            : {torch.cuda.get_device_name(0)}")
else:
    print("  GPU            : none - will use CPU (slower but works)")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  Active device  : {device}")

# 3. Quick tensor + model forward-pass
print()
print("[ Forward-pass smoke test ]")
import torch.nn as nn

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(8, 100)
        )
    def forward(self, x):
        return self.net(x)

model = TinyCNN().to(device)
x = torch.randn(4, 3, 32, 32, device=device)
out = model(x)
assert out.shape == (4, 100), f"Unexpected output shape {out.shape}"
print(f"  Input  : {list(x.shape)}")
print(f"  Output : {list(out.shape)}  [PASS]")

# 4. DataLoader with num_workers=0 (Windows-safe)
print()
print("[ DataLoader (num_workers=0) ]")
from torch.utils.data import TensorDataset, DataLoader
ds = TensorDataset(torch.randn(64, 3, 32, 32), torch.randint(0, 100, (64,)))
loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0)
batches = list(loader)
assert len(batches) == 4
print(f"  64 samples / batch=16 -> {len(batches)} batches  [PASS]")

# 5. torchvision transforms
print()
print("[ torchvision transforms ]")
from torchvision import transforms
import numpy as np
from PIL import Image
tfm = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
])
img = (np.random.rand(32, 32, 3) * 255).astype("uint8")
t = tfm(Image.fromarray(img))
assert t.shape == (3, 32, 32)
print(f"  32x32 RGB -> normalised tensor {list(t.shape)}  [PASS]")

# 6. huggingface_hub accessible
print()
print("[ huggingface_hub ]")
from huggingface_hub import snapshot_download
import inspect
params = list(inspect.signature(snapshot_download).parameters.keys())
assert "local_dir" in params, "local_dir param missing from snapshot_download!"
print(f"  snapshot_download signature OK  [PASS]")
print(f"  (local_dir_use_symlinks removed in >=0.20 — no longer needed)")

# 7. ON_WINDOWS flag
print()
print("[ Windows num_workers guard ]")
ON_WINDOWS = sys.platform.startswith("win")
print(f"  sys.platform = {sys.platform!r}")
print(f"  ON_WINDOWS   = {ON_WINDOWS}")
print(f"  num_workers will be 0: {ON_WINDOWS}  [PASS]")

print()
print("=" * 55)
if all_ok:
    print("ALL CHECKS PASSED - ready to run the notebook!")
else:
    print("SOME CHECKS FAILED - fix the issues above.")
print("=" * 55)
