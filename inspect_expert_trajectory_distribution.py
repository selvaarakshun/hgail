import json
from pathlib import Path

import numpy as np
import pandas as pd

DATASET = Path("gail_experts")

all_traj = []
route_counts = []

for route_idx in range(10):
    path = DATASET / f"route_{route_idx:02d}" / "ep_00" / "episode.json"

    if not path.exists():
        print(f"Missing: {path}")
        continue

    df = pd.read_json(path)

    values = np.stack([
        np.asarray(x, dtype=np.float32)
        for x in df["traj"]
    ])

    if values.ndim != 2 or values.shape[1] != 10:
        raise ValueError(
            f"Unexpected trajectory shape in {path}: {values.shape}"
        )

    all_traj.append(values)
    route_counts.append((route_idx, len(values)))

    print(f"Route {route_idx}: {len(values):,} samples")

X = np.concatenate(all_traj, axis=0)

print("\n========== DATASET SUMMARY ==========")
print("Total samples:", len(X))
print("Trajectory shape:", X.shape)
print("Finite values:", np.isfinite(X).all())

print("\n========== OVERALL DISTRIBUTION ==========")
for q in [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]:
    print(f"{q:>3}th percentile: {np.percentile(X, q):.6f}")

print("\n========== PER-COORDINATE DISTRIBUTION ==========")
print("Coordinates are stored as [x1,y1,x2,y2,...,x5,y5]")

for i in range(10):
    col = X[:, i]
    print(
        f"Coordinate {i + 1:2d}: "
        f"mean={np.mean(col): .5f} | "
        f"std={np.std(col):.5f} | "
        f"min={np.min(col): .5f} | "
        f"max={np.max(col): .5f} | "
        f"p05={np.percentile(col, 5): .5f} | "
        f"p50={np.percentile(col, 50): .5f} | "
        f"p95={np.percentile(col, 95): .5f}"
    )

print("\n========== PER-WAYPOINT DISTRIBUTION ==========")

for i in range(5):
    x = X[:, 2 * i]
    y = X[:, 2 * i + 1]

    print(
        f"Waypoint {i + 1}: "
        f"X mean={x.mean():.5f}, std={x.std():.5f}, "
        f"p05={np.percentile(x, 5):.5f}, "
        f"p95={np.percentile(x, 95):.5f} | "
        f"Y mean={y.mean():.5f}, std={y.std():.5f}, "
        f"p05={np.percentile(y, 5):.5f}, "
        f"p95={np.percentile(y, 95):.5f}"
    )

print("\n========== ABSOLUTE VALUE DISTRIBUTION ==========")
A = np.abs(X)

for q in [50, 75, 90, 95, 99, 100]:
    print(f"Absolute value p{q}: {np.percentile(A, q):.6f}")

print("\n========== ZERO / INVALID CHECKS ==========")
print("Zero coordinates (%):", 100 * np.mean(X == 0))
print("NaN values:", np.isnan(X).sum())
print("Infinite values:", np.isinf(X).sum())

print("\n========== FIRST FIVE SAMPLES ==========")
for row in X[:5]:
    print(np.array2string(row, precision=5, suppress_small=True))

print("\nAnalysis complete.")
