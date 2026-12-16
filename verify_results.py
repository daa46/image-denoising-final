"""Independent post-run checks of the saved experiment (requires local CIFAR-10)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

from experiment import Denoiser, LEVELS, fixed_noisy, gaussian_blur, load_data, model_batch

root = Path(__file__).resolve().parent
config = json.loads((root / "outputs/config.json").read_text())
torch.set_num_threads(4)
train, val, test, ids = load_data(root / "data", config["train_count"], config["val_count"],
                                  config["test_count"], config["seed"], config["test_offset"])
perm = np.random.default_rng(config["seed"] + 1).permutation(10000)
assert not set(ids) & set(perm[:config["test_offset"]]), "Final test intersects pilot-scored images"
scores = pd.read_csv(root / "outputs/per_image_scores.csv")
summary = pd.read_csv(root / "outputs/summary.csv")
paired = pd.read_csv(root / "outputs/paired_differences.csv")
assert len(scores) == config["test_count"] * len(LEVELS) * 3
assert np.isfinite(scores[["mse", "psnr_db", "ssim"]].to_numpy()).all()
assert (scores.mse >= 0).all() and (scores.ssim <= 1.00001).all()
for _, row in summary.iterrows():
    chunk = scores[(scores.noise_sd == row.noise_sd) & (scores.method == row.method)]
    assert len(chunk) == row.n == config["test_count"]
    for source, target in (("mse", "mean_mse"), ("psnr_db", "mean_psnr_db"), ("ssim", "mean_ssim")):
        assert abs(chunk[source].mean() - row[target]) < 2e-5, (row.noise_sd, row.method, target)
model = Denoiser()
model.load_state_dict(torch.load(root / "outputs/best_weights.pt", map_location="cpu", weights_only=True))
checks = []
for j, level in enumerate(LEVELS):
    noisy_all = fixed_noisy(test, level, config["seed"] + 2000 + j)
    positions = [0, 1, 19, 137, len(test) - 1]
    clean = test[positions]
    noisy = noisy_all[positions]
    sigma = config["selected_blur_sigma"][str(level)]
    preds = {"noisy": noisy, "blur": gaussian_blur(noisy, sigma),
             "autoencoder": model_batch(model, noisy, len(noisy))}
    for method, batch in preds.items():
        for k, position in enumerate(positions):
            y = clean[k].permute(1, 2, 0).numpy()
            x = batch[k].permute(1, 2, 0).numpy()
            saved = scores[(scores.noise_sd == level) & (scores.method == method) & (scores.test_id == ids[position])].iloc[0]
            ref = (mean_squared_error(y, x), peak_signal_noise_ratio(y, x, data_range=1.0),
                   structural_similarity(y, x, data_range=1.0, channel_axis=-1))
            for actual, expected in zip(ref, (saved.mse, saved.psnr_db, saved.ssim)):
                assert abs(actual - expected) < 2e-4, (level, method, ids[position], actual, expected)
            checks.append({"noise_sd": level, "method": method, "test_id": int(ids[position])})
for _, row in paired.iterrows():
    level = row.noise_sd
    a = scores[(scores.noise_sd == level) & (scores.method == "autoencoder")].set_index("test_id").psnr_db
    b = scores[(scores.noise_sd == level) & (scores.method == "blur")].set_index("test_id").psnr_db
    d = a - b
    assert abs(d.mean() - row.mean_psnr_gain_vs_blur_db) < 2e-5
    assert abs((d > 0).mean() - row.autoencoder_win_fraction) < 2e-5
result = {"status": "passed", "recomputed_reference_metric_rows": len(checks),
          "final_test_disjoint_from_pilot": True, "summary_means_match": True,
          "paired_means_match": True, "finite_metrics": True}
(root / "outputs/verification.json").write_text(json.dumps(result, indent=2) + "\n")
print(result)
