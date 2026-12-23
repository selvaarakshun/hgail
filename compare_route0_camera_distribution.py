from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

EXPERT = Path("gail_experts/route_00/ep_00")
LIVE = Path("outputs/live_gan_validation/route0_20261222_150401")
OUT = Path("outputs/camera_distribution_analysis")

CAMERAS = ["central_rgb", "left_rgb", "right_rgb"]
OUT.mkdir(parents=True, exist_ok=True)


def stats(path, source, frame, camera):
    image = np.asarray(
        Image.open(path).convert("RGB"),
        dtype=np.float32
    )

    return {
        "source": source,
        "frame": frame,
        "camera": camera,
        "mean_R": image[:, :, 0].mean(),
        "mean_G": image[:, :, 1].mean(),
        "mean_B": image[:, :, 2].mean(),
        "std_R": image[:, :, 0].std(),
        "std_G": image[:, :, 1].std(),
        "std_B": image[:, :, 2].std(),
        "mean_luminance": (
            0.2126 * image[:, :, 0]
            + 0.7152 * image[:, :, 1]
            + 0.0722 * image[:, :, 2]
        ).mean(),
    }


records = []

for camera in CAMERAS:
    expert_dir = EXPERT / camera

    for path in sorted(expert_dir.glob("*.png")):
        records.append(
            stats(path, "expert", int(path.stem), camera)
        )

    for path in sorted(
        (LIVE / "frame_001").parent.glob("frame_*")
    ):
        image_path = path / f"{camera}.png"

        if image_path.exists():
            frame = int(path.name.split("_")[1])
            records.append(
                stats(image_path, "live", frame, camera)
            )

df = pd.DataFrame(records)
df.to_csv(OUT / "route0_full_camera_statistics.csv", index=False)

metrics = [
    "mean_R", "mean_G", "mean_B",
    "std_R", "std_G", "std_B",
    "mean_luminance",
]

print("Total images:", len(df))

for camera in CAMERAS:
    subset = df[df.camera == camera]

    print(f"\n========== {camera} ==========")

    print(
        subset.groupby("source")[metrics]
        .agg(["mean", "std", "min", "max"])
        .round(2)
        .to_string()
    )

    live = subset[subset.source == "live"].sort_values("frame")

    print("\nLive frame-by-frame luminance:")
    print(
        live[["frame", "mean_luminance"]]
        .to_string(index=False)
    )

print("\nSaved:", OUT / "route0_full_camera_statistics.csv")
