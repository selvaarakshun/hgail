from pathlib import Path
import numpy as np
import pandas as pd

root = Path("gail_experts")
all_deltas = []

for route in range(10):
    path = root / f"route_{route:02d}" / "ep_00" / "episode.json"
    df = pd.read_json(path)

    X = np.stack([
        np.asarray(v, dtype=np.float64)
        for v in df["traj"]
    ])

    # Difference between consecutive observations within this route
    delta = np.diff(X, axis=0)
    all_deltas.append(delta)

    print(f"Route {route}: {len(delta)} consecutive transitions")

D = np.concatenate(all_deltas, axis=0)
A = np.abs(D)

print("\n========== CONSECUTIVE TRAJECTORY CHANGE ==========")
print("Transitions:", len(D))

for q in [50, 75, 90, 95, 99, 100]:
    print(f"Absolute change P{q}: {np.percentile(A, q):.6f}")

print("\n========== PER-WAYPOINT CHANGE ==========")

for i in range(5):
    dx = D[:, 2*i]
    dy = D[:, 2*i+1]

    print(f"\nWaypoint {i+1}")
    for name, values in [("X", dx), ("Y", dy)]:
        print(
            f"{name}: "
            f"median_abs={np.median(np.abs(values)):.6f}, "
            f"P90={np.percentile(np.abs(values), 90):.6f}, "
            f"P95={np.percentile(np.abs(values), 95):.6f}, "
            f"P99={np.percentile(np.abs(values), 99):.6f}"
        )

print("\n========== COMPLETE ==========")
