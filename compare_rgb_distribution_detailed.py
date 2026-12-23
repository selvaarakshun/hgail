from pathlib import Path
import numpy as np
from PIL import Image

expert_root = Path("gail_experts/route_00/ep_00")
live_root = Path(
    "outputs/live_gan_validation/route0_20261222_150401"
)

cameras = ["central_rgb", "left_rgb", "right_rgb"]
percentiles = [5, 25, 50, 75, 95]


def load_images(paths):
    images = []
    for path in paths:
        if path.exists():
            images.append(
                np.asarray(Image.open(path).convert("RGB"))
            )
    return images


def describe(images):
    if not images:
        return None

    # Pixel samples across all available frames
    pixels = np.concatenate(
        [im.reshape(-1, 3) for im in images],
        axis=0
    ).astype(np.float32)

    luminance = (
        0.299 * pixels[:, 0]
        + 0.587 * pixels[:, 1]
        + 0.114 * pixels[:, 2]
    )

    return {
        "frames": len(images),
        "rgb_mean": pixels.mean(axis=0),
        "rgb_std": pixels.std(axis=0),
        "lum_mean": luminance.mean(),
        "lum_std": luminance.std(),
        "lum_percentiles": np.percentile(
            luminance, percentiles
        ),
    }


for camera in cameras:
    expert_paths = sorted(
        (expert_root / camera).glob("*.png")
    )

    live_paths = sorted(
        live_root.glob(f"frame_*/{camera}.png")
    )

    expert = describe(load_images(expert_paths))
    live = describe(load_images(live_paths))

    print("\n", "=" * 60)
    print(camera)
    print("=" * 60)

    for name, result in [
        ("EXPERT", expert),
        ("LIVE", live),
    ]:
        if result is None:
            print(name, "NO IMAGES")
            continue

        print("\n", name)
        print("Frames:", result["frames"])
        print("RGB mean:", result["rgb_mean"])
        print("RGB std:", result["rgb_std"])
        print("Luminance mean:", result["lum_mean"])
        print("Luminance std:", result["lum_std"])
        print("Luminance percentiles:", result["lum_percentiles"])
