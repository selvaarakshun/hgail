from pathlib import Path
import json

import numpy as np
import torch
from torchvision import transforms
from PIL import Image

from rl_birdview.models.gan_layers import GeneratorUNet


CHECKPOINT = Path("saved_models/fake_birdview/generator_2.pth")
LIVE_ROOT = Path("outputs/live_gan_validation/route0_20261222_150401")

FRAMES = [10, 30, 50, 56]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Based on observed consecutive expert trajectory changes
MAGNITUDES = {
    "small": 0.006,
    "moderate": 0.020,
    "large": 0.054,
    "stress": 0.160,
}

# Test representative waypoints: first, middle, last
WAYPOINTS = [0, 2, 4]

resize = transforms.Resize((192, 192))


def load_inputs(frame):
    folder = LIVE_ROOT / f"frame_{frame:03d}"
    images = []

    for name in ["central_rgb", "left_rgb", "right_rgb"]:
        image = Image.open(folder / f"{name}.png").convert("RGB")
        array = np.asarray(image).copy()

        tensor = torch.from_numpy(array).permute(2, 0, 1)
        tensor = tensor.float().unsqueeze(0)
        tensor = (tensor - 127.5) / 127.5
        tensor = resize(tensor)

        images.append(tensor)

    rgb = torch.cat(images, dim=1).to(DEVICE)

    metadata = json.loads(
        (folder / "metadata.json").read_text()
    )

    cmd = torch.tensor(
        metadata["command"], dtype=torch.float32
    ).unsqueeze(0).to(DEVICE)

    traj = torch.tensor(
        metadata["trajectory"], dtype=torch.float32
    ).unsqueeze(0).to(DEVICE)

    actual = np.asarray(
        Image.open(folder / "actual_birdview.png").convert("RGB")
    ).copy()

    actual = torch.from_numpy(actual).permute(2, 0, 1).float()

    return rgb, cmd, traj, actual


def prediction_to_numpy(prediction):
    return (
        prediction[0].detach().cpu().numpy() * 127.5 + 127.5
    ).clip(0, 255)


def main():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    generator = GeneratorUNet(in_channels=9, out_channels=3)

    weights = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True,
    )

    generator.load_state_dict(weights, strict=True)
    generator.to(DEVICE)
    generator.eval()

    output_root = Path("outputs/trajectory_perturbations")
    output_root.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)
    print("Checkpoint:", CHECKPOINT)
    print("Magnitudes:", MAGNITUDES)
    print("Waypoints:", [w + 1 for w in WAYPOINTS])

    summary = []

    for frame in FRAMES:
        rgb, cmd, traj, actual = load_inputs(frame)

        frame_dir = output_root / f"frame_{frame:03d}"
        frame_dir.mkdir(parents=True, exist_ok=True)

        with torch.inference_mode():
            baseline = generator(rgb, cmd, traj)

        baseline_np = prediction_to_numpy(baseline)
        actual_np = actual.numpy()

        baseline_error = np.abs(baseline_np - actual_np)
        baseline_mae = baseline_error.mean(axis=(1, 2))

        print(f"\n========== FRAME {frame} ==========")
        print(
            "Baseline MAE | "
            f"Road {baseline_mae[0]:.3f} | "
            f"Route {baseline_mae[1]:.3f} | "
            f"Lane {baseline_mae[2]:.3f}"
        )

        baseline_image = (
            baseline_np.transpose(1, 2, 0).astype(np.uint8)
        )
        Image.fromarray(baseline_image).save(
            frame_dir / "baseline.png"
        )

        for waypoint in WAYPOINTS:
            for coordinate in range(2):
                index = waypoint * 2 + coordinate
                axis_name = "X" if coordinate == 0 else "Y"

                for magnitude_name, magnitude in MAGNITUDES.items():
                    for sign in [-1, 1]:
                        perturbed = traj.clone()
                        perturbed[0, index] += sign * magnitude

                        with torch.inference_mode():
                            prediction = generator(
                                rgb, cmd, perturbed
                            )

                        pred_np = prediction_to_numpy(prediction)
                        error = np.abs(pred_np - actual_np)

                        channel_mae = error.mean(axis=(1, 2))

                        output_difference = np.abs(
                            pred_np - baseline_np
                        ).mean()

                        direction = "plus" if sign > 0 else "minus"

                        name = (
                            f"wp{waypoint + 1}_{axis_name}_"
                            f"{magnitude_name}_{direction}"
                        )

                        Image.fromarray(
                            pred_np.transpose(1, 2, 0).astype(np.uint8)
                        ).save(frame_dir / f"{name}.png")

                        row = {
                            "frame": frame,
                            "variant": name,
                            "waypoint": waypoint + 1,
                            "coordinate": axis_name,
                            "magnitude": magnitude,
                            "direction": direction,
                            "road_mae": float(channel_mae[0]),
                            "route_mae": float(channel_mae[1]),
                            "lane_mae": float(channel_mae[2]),
                            "output_difference": float(output_difference),
                        }

                        summary.append(row)

                        print(
                            f"{name:35s} | "
                            f"Road {channel_mae[0]:7.3f} | "
                            f"Route {channel_mae[1]:7.3f} | "
                            f"Lane {channel_mae[2]:7.3f} | "
                            f"Output Δ {output_difference:7.3f}"
                        )

    import pandas as pd

    df = pd.DataFrame(summary)
    csv_path = output_root / "trajectory_perturbation_results.csv"
    df.to_csv(csv_path, index=False)

    print("\n========== EXPERIMENT COMPLETE ==========")
    print("Total perturbation tests:", len(df))
    print("CSV:", csv_path)
    print("Images:", output_root)


if __name__ == "__main__":
    main()
