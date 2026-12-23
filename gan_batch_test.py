import torch
from rl_birdview.models.gan_layers import GanFakeBirdview
from rl_birdview.models.discriminator import ExpertDataset
from torch.utils.data import DataLoader

print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))

model = GanFakeBirdview(traj_plot=False)

dataset = ExpertDataset(
    "gail_experts",
    n_routes=10,
    n_eps=1
)

loader = DataLoader(
    dataset,
    batch_size=40,
    shuffle=True,
    num_workers=8
)

print("Dataset samples:", len(dataset))

batch = next(iter(loader))
obs_dict, _ = batch

print("Starting one CGAN training batch...")

loss_d, loss_g, loss_pixel, loss_adv = model.train_batch(obs_dict)

print("\nBATCH TEST PASSED")
print("Discriminator loss:", loss_d)
print("Generator loss:", loss_g)
print("Pixel loss:", loss_pixel)
print("Adversarial loss:", loss_adv)
print("GPU memory allocated (GB):",
      round(torch.cuda.memory_allocated() / 1024**3, 2))
print("GPU memory reserved (GB):",
      round(torch.cuda.memory_reserved() / 1024**3, 2))
