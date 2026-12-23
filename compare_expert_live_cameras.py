from pathlib import Path
import random

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

EXPERT_ROOT = Path("gail_experts")
LIVE_ROOT = Path("outputs/live_gan_validation/route0_20261222_150401")
OUTPUT = Path("outputs/camera_distribution_analysis")

CAMERAS = ["central_rgb", "left_rgb", "right_rgb"]
LIVE_FRAMES = [10, 30, 50, 56]
random.seed(42)

OUTPUT.mkdir(parents=True, exist_ok=True)


def load_image(path):
    return np.asarray(Image.open(path).convert("RGB"))


def image_stats(image):
    return {
        "height": image.shape[0],
        "width": image.shape[1],
        "mean_R": image[:, :, 0].mean(),
        "mean_G": image[:, :, 1].mean(),
        "mean_B": image[:, :, 2].mean(),
        "std_R": image[:, :, 0].std(),
        "std_G": image[:, :, 1].std(),
        "std_B": image[:, :, 2].std(),
        "p05": np.percentile(image, 5),
        "p50": np.percentile(image, 50),
        "p95": np.percentile(image, 95),
    }


def main():
    records = []
    contact_images = []

    # Sample 20 expert frames from each route.
    for route in range(10):
        episode = EXPERT_ROOT / f"route_{route:02d}" / "ep_00"

        available = sorted(
            p.stem for p in (episode / "central_rgb").glob("*.png")
        )

        selected = sorted(
            random.sample(available, min(20, len(available)))
        )

        for step in selected:
            for camera in CAMERAS:
                path = episode / camera / f"{step}.png"
                image = load_image(path)

                records.append({
                    "source": "expert",
                    "route": route,
                    "frame": step,
                    "camera": camera,
                    **image_stats(image),
                })

                if step == selected[0]:
                    contact_images.append(
                        (f"Expert R{route} {camera}", image)
                    )

    # Include every saved live frame.
    for frame in LIVE_FRAMES:
        folder = LIVE_ROOT / f"frame_{frame:03d}"

        for camera in CAMERAS:
            path = folder / f"{camera}.png"
            image = load_image(path)

            records.append({
                "source": "live",
                "route": -1,
                "frame": frame,
                "camera": camera,
                **image_stats(image),
            })

            contact_images.append(
                (f"Live F{frame} {camera}", image)
            )

    df = pd.DataFrame(records)
    csv_path = OUTPUT / "camera_statistics.csv"
    df.to_csv(csv_path, index=False)

    print("\n========== IMAGE DIMENSIONS ==========")
    print(df.groupby(["source", "camera"])[
        ["height", "width"]
    ].agg(["min", "max", "mean"]).to_string())

    metrics = [
        "mean_R", "mean_G", "mean_B",
        "std_R", "std_G", "std_B",
        "p05", "p50", "p95",
    ]

    print("\n========== EXPERT VS LIVE STATISTICS ==========")

    for camera in CAMERAS:
        subset = df[df["camera"] == camera]

        print(f"\n--- {camera} ---")

        grouped = subset.groupby("source")[metrics].mean()
        print(grouped.round(2).to_string())

    # Create a visual contact sheet.
    thumb_w, thumb_h = 256, 144
    label_h = 28
    columns = 4
    rows = (len(contact_images) + columns - 1) // columns

    sheet = Image.new(
        "RGB",
        (columns * thumb_w, rows * (thumb_h + label_h)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)

    for index, (label, image) in enumerate(contact_images):
        thumb = Image.fromarray(image).resize((thumb_w, thumb_h))

        x = (index % columns) * thumb_w
        y = (index // columns) * (thumb_h + label_h)

        sheet.paste(thumb, (x, y))
        draw.text((x + 4, y + thumb_h + 4), label, fill="black")

    contact_path = OUTPUT / "camera_contact_sheet.png"
    sheet.save(contact_path)

    print("\n========== COMPLETE ==========")
    print("Statistics:", csv_path)
    print("Contact sheet:", contact_path)
    print("Expert images sampled:", len(df[df.source == "expert"]))
    print("Live images:", len(df[df.source == "live"]))


if __name__ == "__main__":
    main()
