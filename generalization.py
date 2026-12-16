"""Optional, separate salt-and-pepper test. Uses frozen Gaussian-trained weights."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from experiment import Denoiser, gaussian_blur, load_data, model_batch, scores

root = Path(__file__).resolve().parent
output = root / "outputs"
config = json.loads((output / "config.json").read_text())
torch.set_num_threads(config["threads"])
_, _, clean, ids = load_data(root / "data", config["train_count"], config["val_count"],
                              config["test_count"], config["seed"], config["test_offset"])
model = Denoiser()
model.load_state_dict(torch.load(output / "best_weights.pt", map_location="cpu", weights_only=True))
model.eval()
# Ten percent of RGB pixel locations are changed: 5% to black, 5% to white.
g = torch.Generator().manual_seed(config["seed"] + 3000)
u = torch.rand((len(clean), 1, 32, 32), generator=g)
corrupt = torch.where(u < .05, torch.zeros_like(clean),
                      torch.where(u < .10, torch.ones_like(clean), clean))
blur = torch.cat([gaussian_blur(x, config["selected_blur_sigma"]["0.1"])
                  for x in corrupt.split(config["batch_size"])])
auto = model_batch(model, corrupt, config["batch_size"])
rows, summary = [], []
for method, pred in (("corrupt", corrupt), ("gaussian_blur", blur), ("autoencoder", auto)):
    mse, psnr, ssim = scores(clean, pred)
    for i, id_ in enumerate(ids):
        rows.append({"test_id": int(id_), "method": method, "mse": float(mse[i]),
                     "psnr_db": float(psnr[i]), "ssim": float(ssim[i])})
    summary.append({"corruption": "salt-and-pepper 10% RGB pixel locations (5% black, 5% white)",
                    "method": method, "n": len(clean), "mean_mse": float(mse.mean()),
                    "mean_psnr_db": float(psnr.mean()), "mean_ssim": float(ssim.mean())})
for name, data in (("salt_pepper_scores.csv", rows), ("salt_pepper_summary.csv", summary)):
    with (output / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0]); w.writeheader(); w.writerows(data)
fig, ax = plt.subplots(1, 4, figsize=(9.6, 2.8))
for a, name, image in zip(ax, ("Clean", "Salt-and-pepper", "Gaussian blur", "Autoencoder"),
                          (clean[0], corrupt[0], blur[0], auto[0])):
    a.imshow(image.permute(1, 2, 0).numpy(), vmin=0, vmax=1)
    a.set_title(name); a.axis("off")
fig.suptitle(f"Separate generalization test · CIFAR-10 test #{int(ids[0])}")
fig.tight_layout(); fig.savefig(output / "salt_pepper.png", dpi=170); plt.close(fig)
print("Salt-and-pepper generalization (no retraining or retuning):", summary)
