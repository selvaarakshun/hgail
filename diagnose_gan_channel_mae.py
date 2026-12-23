from pathlib import Path

import torch
import numpy as np
from torch.utils.data import DataLoader

from rl_birdview.models.gan_layers import GanFakeBirdview
from rl_birdview.models.discriminator import ExpertDataset


CHECKPOINTS = [
    "saved_models/fake_birdview/generator_0.pth",
    "saved_models/fake_birdview/generator_2.pth",
]

CHANNEL_NAMES = ["Road", "Route", "Lane"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Avoid excessive CPU thread usage.
torch.set_num_threads(8)

print("Device:", DEVICE)
print("CPU threads:", torch.get_num_threads())

dataset = ExpertDataset(
    "gail_experts",
    n_routes=10,
    n_eps=1,
)

loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=False,
    num_workers=4,
    pin_memory=(DEVICE.type == "cuda"),
)

print("Expert samples:", len(dataset))
print("Evaluation batch size: 64")

# Construct the original hGAIL generator architecture.
model = GanFakeBirdview(traj_plot=False)
model.generator.eval()

results = {}

for checkpoint in CHECKPOINTS:
    print(f"\nEvaluating {checkpoint}")

    state = torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True,
    )

    model.generator.load_state_dict(state, strict=True)
    model.generator.eval()

    channel_error_sum = torch.zeros(3, dtype=torch.float64)
    total_pixels = 0
    processed_samples = 0

    with torch.inference_mode():
        for batch_idx, (obs_dict, _) in enumerate(loader):

            rgb_array = []

            for key in ["central_rgb", "left_rgb", "right_rgb"]:
                rgb = (obs_dict[key].float() - 127.5) / 127.5
                rgb = model.transforms(rgb)
                rgb_array.append(rgb)

            rgb = torch.cat(rgb_array, dim=1).to(
                DEVICE, non_blocking=True
            )

            cmd = obs_dict["cmd"].float().to(
                DEVICE, non_blocking=True
            )

            traj = obs_dict["traj"].float().to(
                DEVICE, non_blocking=True
            )

            real = obs_dict["birdview"].float().to(
                DEVICE, non_blocking=True
            )

            generated = model.generator(rgb, cmd, traj)
            generated = generated * 127.5 + 127.5

            # Sum absolute errors independently for each channel.
            errors = (generated - real).abs().sum(dim=(0, 2, 3))

            channel_error_sum += errors.double().cpu()

            batch_size = real.shape[0]
            processed_samples += batch_size
            total_pixels += batch_size * real.shape[2] * real.shape[3]

            if (batch_idx + 1) % 50 == 0:
                print(
                    f"  Processed {processed_samples}/{len(dataset)} samples"
                )

    channel_mae = channel_error_sum / total_pixels

    results[Path(checkpoint).stem] = channel_mae.numpy()

    print("\nResults for", Path(checkpoint).stem)
    for name, value in zip(CHANNEL_NAMES, channel_mae):
        print(f"{name:8s} MAE: {value.item():.6f}")

print("\n========== FINAL COMPARISON ==========")
print(f"{'Channel':<12} {'Generator 0':>14} {'Generator 2':>14}")
print("-" * 42)

for i, name in enumerate(CHANNEL_NAMES):
    g0 = results["generator_0"][i]
    g2 = results["generator_2"][i]
    improvement = (g0 - g2) / g0 * 100

    print(
        f"{name:<12} {g0:14.6f} {g2:14.6f}"
        f"   ({improvement:+.2f}%)"
    )

print("\nFull-dataset channel evaluation completed.")
