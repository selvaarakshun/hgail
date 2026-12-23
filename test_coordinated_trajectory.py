from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from torchvision import transforms
from PIL import Image

from rl_birdview.models.gan_layers import GeneratorUNet


CHECKPOINT = Path("saved_models/fake_birdview/generator_2.pth")
LIVE_ROOT = Path("outputs/live_gan_validation/route0_20261222_150401")

FRAMES = [10, 30, 50, 56]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SHIFTS = [0.020, 0.054, 0.160]
SCALES = [0.75, 0.90, 1.10, 1.25]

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


def evaluate(generator, rgb, cmd, test_traj, baseline_np, actual_np):
    with torch.inference_mode():
        prediction = generator(rgb, cmd, test_traj)

    pred_np = prediction_to_numpy(prediction)

    error = np.abs(pred_np - actual_np)
    difference = np.abs(pred_np - baseline_np)

    return {
        "road_mae": float(error[0].mean()),
        "route_mae": float(error[1].mean()),
        "lane_mae": float(error[2].mean()),
        "output_difference": float(difference.mean()),
        "prediction": pred_np,
    }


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

    output_root = Path("outputs/coordinated_trajectory")
    output_root.mkdir(parents=True, exist_ok=True)

    results = []

    print("Device:", DEVICE)
    print("Checkpoint:", CHECKPOINT)
    print("Frames:", FRAMES)

    for frame in FRAMES:
        rgb, cmd, traj, actual = load_inputs(frame)

        actual_np = actual.numpy()
        baseline_result = evaluate(
            generator, rgb, cmd, traj,
            prediction_to_numpy(
                generator(rgb, cmd, traj)
            ),
            actual_np,
        )

        # Use the original prediction as the comparison baseline.
        baseline_np = baseline_result["prediction"]

        frame_dir = output_root / f"frame_{frame:03d}"
        frame_dir.mkdir(parents=True, exist_ok=True)

        Image.fromarray(
            baseline_np.transpose(1, 2, 0).astype(np.uint8)
        ).save(frame_dir / "baseline.png")

        baseline_mae = (
            baseline_result["road_mae"],
            baseline_result["route_mae"],
            baseline_result["lane_mae"],
        )

        print(f"\n========== FRAME {frame} ==========")
        print(
            f"Baseline | Road {baseline_mae[0]:.3f} | "
            f"Route {baseline_mae[1]:.3f} | "
            f"Lane {baseline_mae[2]:.3f}"
        )

        variants = []

        # Shift every waypoint's X coordinate together.
        for magnitude in SHIFTS:
            for sign in [-1, 1]:
                test = traj.clone()
                test[:, 0::2] += sign * magnitude

                variants.append((
                    f"all_X_{'plus' if sign > 0 else 'minus'}_{magnitude}",
                    test,
                    "all_X",
                    sign * magnitude,
                ))

        # Shift every waypoint's Y coordinate together.
        for magnitude in SHIFTS:
            for sign in [-1, 1]:
                test = traj.clone()
                test[:, 1::2] += sign * magnitude

                variants.append((
                    f"all_Y_{'plus' if sign > 0 else 'minus'}_{magnitude}",
                    test,
                    "all_Y",
                    sign * magnitude,
                ))

        # Shift all ten trajectory coordinates together.
        for magnitude in SHIFTS:
            for sign in [-1, 1]:
                test = traj.clone()
                test += sign * magnitude

                variants.append((
                    f"all_XY_{'plus' if sign > 0 else 'minus'}_{magnitude}",
                    test,
                    "all_XY",
                    sign * magnitude,
                ))

        # Scale all coordinates around zero.
        for scale in SCALES:
            test = traj * scale

            variants.append((
                f"scale_{scale}",
                test,
                "scale",
                scale,
            ))

        for name, test_traj, operation, value in variants:
            result = evaluate(
                generator, rgb, cmd, test_traj,
                baseline_np, actual_np,
            )

            Image.fromarray(
                result["prediction"].transpose(1, 2, 0).astype(np.uint8)
            ).save(frame_dir / f"{name}.png")

            row = {
                "frame": frame,
                "variant": name,
                "operation": operation,
                "value": value,
                "road_mae": result["road_mae"],
                "route_mae": result["route_mae"],
                "lane_mae": result["lane_mae"],
                "output_difference": result["output_difference"],
            }

            results.append(row)

            print(
                f"{name:32s} | "
                f"Road {result['road_mae']:7.3f} | "
                f"Route {result['route_mae']:7.3f} | "
                f"Lane {result['lane_mae']:7.3f} | "
                f"Output Δ {result['output_difference']:7.3f}"
            )

    df = pd.DataFrame(results)
    csv_path = output_root / "coordinated_trajectory_results.csv"
    df.to_csv(csv_path, index=False)

    print("\n========== COMPLETE ==========")
    print("Total tests:", len(df))
    print("CSV:", csv_path)
    print("Images:", output_root)


if __name__ == "__main__":
    main()
