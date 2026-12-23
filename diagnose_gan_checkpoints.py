from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from rl_birdview.models.gan_layers import GanFakeBirdview
from rl_birdview.models.discriminator import ExpertDataset


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT = Path("outputs/gan_diagnostics")
OUTPUT.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = [
    "saved_models/fake_birdview/generator_0.pth",
    "saved_models/fake_birdview/generator_2.pth",
]

print("Device:", DEVICE)

dataset = ExpertDataset(
    "gail_experts",
    n_routes=10,
    n_eps=1,
)

loader = DataLoader(
    dataset,
    batch_size=10,
    shuffle=False,
    num_workers=0,
)

# Construct the original architecture without changing its training code.
model = GanFakeBirdview(traj_plot=False)

def to_uint8(tensor):
    array = tensor.detach().cpu().float().numpy()
    array = np.transpose(array, (1, 2, 0))
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)

for checkpoint in CHECKPOINTS:
    print("\nEvaluating:", checkpoint)

    state = torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True,
    )

    model.generator.load_state_dict(state, strict=True)
    model.generator.eval()

    checkpoint_name = Path(checkpoint).stem
    output_dir = OUTPUT / checkpoint_name
    output_dir.mkdir(parents=True, exist_ok=True)

    absolute_errors = []
    image_count = 0

    with torch.no_grad():
        for batch in loader:
            obs_dict, _ = batch

            rgb_array = []

            for key in ["central_rgb", "left_rgb", "right_rgb"]:
                image = (obs_dict[key].float() - 127.5) / 127.5
                image = model.transforms(image)
                rgb_array.append(image)

            rgb = torch.cat(rgb_array, dim=1).to(DEVICE)
            cmd = obs_dict["cmd"].float().to(DEVICE)
            traj = obs_dict["traj"].float().to(DEVICE)

            generated = model.generator(rgb, cmd, traj)
            generated = generated * 127.5 + 127.5

            real = obs_dict["birdview"].float()

            # Keep the same samples paired.
            for i in range(generated.shape[0]):
                pred = generated[i]
                target = real[i]

                pred_np = to_uint8(pred)
                target_np = to_uint8(target)

                error = np.abs(
                    pred.detach().cpu().numpy()
                    - target.detach().cpu().numpy()
                ).mean()

                absolute_errors.append(float(error))

                if image_count < 20:
                    Image.fromarray(pred_np).save(
                        output_dir / f"generated_{image_count:03d}.png"
                    )
                    Image.fromarray(target_np).save(
                        output_dir / f"real_{image_count:03d}.png"
                    )

                image_count += 1

    print("Samples evaluated:", image_count)
    print("Mean pixel MAE (0-255 scale):",
          round(float(np.mean(absolute_errors)), 3))
    print("Images saved:", output_dir)

print("\nDiagnostic complete.")
