from pathlib import Path
import sys
import torch
from lab3.model import UNet, Diffusion
from lab3.report import grid

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
torch.manual_seed(seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = UNet(32)
state = torch.load("/lab/outputs/full/last.pt", map_location="cpu", weights_only=True)
model.load_state_dict(state["ema"])
model.to(device).eval()
labels = torch.arange(10, device=device).repeat(4)
trace = []
samples = Diffusion(1000, device).sample(model, labels, 1000, 1.0, ddpm=True, trace=trace)
assert torch.isfinite(samples).all()
grid(Path(f"/show/items_{seed}.png"), samples)
grid(Path(f"/show/process_{seed}.png"), torch.cat(trace))
print(device, seed, samples.shape)

