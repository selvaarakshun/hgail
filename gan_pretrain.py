import time
import torch
from rl_birdview.models.gan_layers import GanFakeBirdview

print("Starting hGAIL CGAN pretraining")
print("GPU:", torch.cuda.get_device_name(0))
print("Dataset: 20,884 expert samples")
print("Batch size: 40 | Epochs: 4")

start = time.time()

model = GanFakeBirdview(traj_plot=False)
model.pretrain()

elapsed = time.time() - start

print("\nCGAN PRETRAINING COMPLETED")
print("Elapsed time (minutes):", round(elapsed / 60, 2))
print("GPU peak memory (GB):",
      round(torch.cuda.max_memory_allocated() / 1024**3, 2))
