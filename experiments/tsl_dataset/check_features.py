import numpy as np
from pathlib import Path

features_dir = Path("experiments/tsl_dataset/features/SELF")
files = sorted(features_dir.glob("*.npy"))
print(f"Files found: {len(files)}")

# Check first file
d = np.load(files[0])
print(f"File: {files[0].name}")
print(f"Shape: {d.shape}")  # (frames, 180)
print(f"Range: [{d.min():.3f}, {d.max():.3f}]")