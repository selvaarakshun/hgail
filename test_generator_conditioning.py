from pathlib import Path
import json

import numpy as np
import torch
from torchvision import transforms
from PIL import Image, ImageDraw

from rl_birdview.models.gan_layers import GeneratorUNet


CHECKPOINT = Path("saved_models/fake_birdview/generator_2.pth")
LIVE_ROOT = Path("outputs/live_gan_validation/route0_20261222_150401")

FRAMES = [10, 30, 50, 56]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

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

    return rgb, cmd, traj, actual, folder


def save_prediction(prediction, path):
    image = prediction[0].detach().cpu()
    image = image * 127.5 + 127.5
    image = image.clamp(0, 255).byte()

    image = image.permute(1, 2, 0).numpy()
    Image.fromarray(image).save(path)


def main():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    print("Device:", DEVICE)
    print("Loading generator:", CHECKPOINT)

    generator = GeneratorUNet(in_channels=9, out_channels=3)

    weights = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True,
    )

    generator.load_state_dict(weights, strict=True)
    generator.to(DEVICE)
    generator.eval()

    output_root = Path("outputs/conditioning_sensitivity")
    output_root.mkdir(parents=True, exist_ok=True)

    channel_names = ["road", "route", "lane"]

    for frame in FRAMES:
        rgb, cmd, traj, actual, folder = load_inputs(frame)

        variants = {
            "A_baseline": (cmd, traj),
            "B_zero_trajectory": (cmd, torch.zeros_like(traj)),
            "C_reversed_trajectory": (
                cmd,
                traj.reshape(1, 5, 2).flip(1).reshape(1, 10),
            ),
            "D_zero_command": (torch.zeros_like(cmd), traj),
        }

        frame_output = output_root / f"frame_{frame:03d}"
        frame_output.mkdir(parents=True, exist_ok=True)

        predictions = {}
        baseline = None

        with torch.inference_mode():
            for name, (test_cmd, test_traj) in variants.items():
                prediction = generator(rgb, test_cmd, test_traj)

                if name == "A_baseline":
                    baseline = prediction.clone()

                predictions[name] = prediction

                save_prediction(
                    prediction,
                    frame_output / f"{name}.png",
                )

        actual_np = actual.numpy()

        print(f"\n========== FRAME {frame} ==========")

        for name, prediction in predictions.items():
            pred = (
                prediction[0].detach().cpu().numpy() * 127.5
                + 127.5
            )
            pred = np.clip(pred, 0, 255)

            error = np.abs(pred - actual_np)

            mae = [
                float(error[c].mean())
                for c in range(3)
            ]

            difference = float(
                torch.abs(prediction - baseline).mean().item()
                * 127.5
            )

            print(
                f"{name:25s} | "
                f"Road {mae[0]:7.3f} | "
                f"Route {mae[1]:7.3f} | "
                f"Lane {mae[2]:7.3f} | "
                f"vs baseline {difference:7.3f}"
            )

    print("\nResults saved to:", output_root)


if __name__ == "__main__":
    main()
