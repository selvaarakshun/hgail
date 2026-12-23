from pathlib import Path
import numpy as np
from PIL import Image

expert_root = Path("gail_experts/route_00/ep_00")
live_root = Path("outputs/live_gan_validation/route0_20261222_150401")

cameras = ["central_rgb", "left_rgb", "right_rgb"]


def frame_stats(path):
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)

    lum = (
        0.299 * img[:, :, 0]
        + 0.587 * img[:, :, 1]
        + 0.114 * img[:, :, 2]
    )

    return [
        img[:, :, 0].mean(),
        img[:, :, 1].mean(),
        img[:, :, 2].mean(),
        lum.mean(),
        lum.std(),
    ]


for camera in cameras:
    expert_paths = sorted((expert_root / camera).glob("*.png"))
    live_paths = sorted(live_root.glob(f"frame_*/{camera}.png"))

    expert = np.array([frame_stats(p) for p in expert_paths])
    live = np.array([frame_stats(p) for p in live_paths])

    print("\n", "=" * 55)
    print(camera)
    print("=" * 55)

    for name, arr in [("EXPERT", expert), ("LIVE", live)]:
        print(name, "frames:", len(arr))
        print("Mean RGB:", np.round(arr[:, :3].mean(axis=0), 2))
        print("Std across frame RGB means:", np.round(arr[:, :3].std(axis=0), 2))
        print("Mean frame luminance:", round(arr[:, 3].mean(), 2))
        print("Std across frame luminance means:", round(arr[:, 3].std(), 2))
        print("Mean within-frame luminance std:", round(arr[:, 4].mean(), 2))
