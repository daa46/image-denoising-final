"""Reproducible CIFAR-10 denoising experiment for CSCI E-89 Deep Learning.

Run from the project root: python experiment.py run. No labels enter training.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10

LEVELS = (0.05, 0.10, 0.20)
BLUR_GRID = (0.4, 0.7, 1.0, 1.3)


class Denoiser(nn.Module):
    """Compact residual encoder-decoder with an 8x8 spatial bottleneck."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(24, 24, 3, padding=1), nn.ReLU())
        self.down1 = nn.Sequential(nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.ReLU())
        self.down2 = nn.Sequential(nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.ReLU(),
                                   nn.Conv2d(64, 64, 3, padding=1), nn.ReLU())
        self.up1 = nn.Sequential(nn.ConvTranspose2d(64, 48, 4, stride=2, padding=1), nn.ReLU())
        self.fuse1 = nn.Sequential(nn.Conv2d(96, 48, 3, padding=1), nn.ReLU())
        self.up2 = nn.Sequential(nn.ConvTranspose2d(48, 24, 4, stride=2, padding=1), nn.ReLU())
        self.fuse2 = nn.Sequential(nn.Conv2d(48, 24, 3, padding=1), nn.ReLU())
        self.head = nn.Conv2d(24, 3, 3, padding=1)

    def forward(self, x):
        # Learned same-resolution skips preserve detail; the 8x8 latent carries context.
        e0 = self.stem(x)      # 24 x 32 x 32
        e1 = self.down1(e0)    # 48 x 16 x 16
        z = self.down2(e1)     # 64 x 8 x 8
        u1 = self.fuse1(torch.cat((self.up1(z), e1), dim=1))
        u0 = self.fuse2(torch.cat((self.up2(u1), e0), dim=1))
        return (x + self.head(u0)).clamp(0, 1)


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Depthwise Gaussian convolution; sigma is blur width, not noise SD."""
    radius = max(1, math.ceil(3 * sigma))
    p = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-0.5 * (p / sigma) ** 2)
    k = (k / k.sum())[:, None] * (k / k.sum())[None, :]
    k = k.expand(x.shape[1], 1, -1, -1).contiguous()
    return F.conv2d(F.pad(x, (radius,) * 4, mode="reflect"), k, groups=x.shape[1]).clamp(0, 1)


def fixed_noisy(clean, level, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (clean + torch.randn(clean.shape, generator=gen) * level).clamp(0, 1)


def scores(clean, pred):
    mse = (clean - pred).square().flatten(1).mean(1).numpy()
    psnr = -10 * np.log10(np.maximum(mse, 1e-12))
    a = clean.permute(0, 2, 3, 1).numpy()
    b = pred.permute(0, 2, 3, 1).numpy()
    ssim = [structural_similarity(x, y, data_range=1.0, channel_axis=-1)
            for x, y in zip(a, b)]
    return mse, psnr, np.asarray(ssim)


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def load_data(root, n_train, n_val, n_test, seed, test_offset=0):
    train_data = CIFAR10(root=str(root), train=True, download=False)
    test_data = CIFAR10(root=str(root), train=False, download=False)
    assert n_train + n_val <= len(train_data) and test_offset + n_test <= len(test_data)
    g = np.random.default_rng(seed)
    order = g.permutation(len(train_data))
    tr_idx, va_idx = order[:n_train], order[n_train:n_train + n_val]
    te_idx = np.random.default_rng(seed + 1).permutation(len(test_data))[test_offset:test_offset + n_test]
    assert not set(tr_idx) & set(va_idx)
    def tensor(data, idx):
        return torch.from_numpy(np.asarray(data.data[idx]).copy()).permute(0, 3, 1, 2).float().div_(255)
    return tensor(train_data, tr_idx), tensor(train_data, va_idx), tensor(test_data, te_idx), te_idx


def model_batch(model, x, batch_size):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b) for b in x.split(batch_size)])


def validation_loss(model, val, batch_size, seed):
    total = 0.0
    with torch.no_grad():
        for j, level in enumerate(LEVELS):
            noisy = fixed_noisy(val, level, seed + 1000 + j)
            pred = model_batch(model, noisy, batch_size)
            total += F.mse_loss(pred, val).item()
    return total / len(LEVELS)


def smoke_check(train, seed, output):
    torch.manual_seed(seed)
    model = Denoiser()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    before = [p.detach().clone() for p in model.parameters()]
    x = train[:32]
    y = fixed_noisy(x, 0.10, seed + 5)
    t0 = time.perf_counter()
    loss = F.mse_loss(model(y), x)
    loss.backward()
    opt.step()
    seconds = time.perf_counter() - t0
    assert torch.isfinite(loss)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    path = output / "smoke_weights.pt"
    torch.save(model.state_dict(), path)
    reload = Denoiser()
    reload.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    a, b = model_batch(model, y, 32), model_batch(reload, y, 32)
    assert torch.equal(a, b) and a.shape == x.shape and 0 <= a.min() and a.max() <= 1
    path.unlink()
    result = {"loss": loss.item(), "batch_seconds": seconds, "save_reload_identical": True,
              "weights_changed": True, "finite": True, "output_range": [a.min().item(), a.max().item()]}
    save_json(output / "smoke.json", result)
    return result


def train_model(train, val, epochs, batch_size, seed, output):
    torch.manual_seed(seed)
    model = Denoiser()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    rng = torch.Generator().manual_seed(seed + 30)
    best = float("inf")
    history = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(train), generator=rng)
        total = 0.0
        for ids in perm.split(batch_size):
            clean = train[ids]
            level_ids = torch.randint(len(LEVELS), (len(ids),), generator=rng)
            sigma = torch.tensor(LEVELS)[level_ids].view(-1, 1, 1, 1)
            noisy = (clean + torch.randn(clean.shape, generator=rng) * sigma).clamp(0, 1)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(noisy), clean)
            assert torch.isfinite(loss), f"Nonfinite training loss in epoch {epoch}"
            loss.backward()
            opt.step()
            total += loss.item() * len(ids)
        vloss = validation_loss(model, val, batch_size, seed)
        row = {"epoch": epoch, "train_mse": total / len(train), "validation_mse": vloss,
               "elapsed_seconds": round(time.perf_counter() - start, 1)}
        history.append(row)
        print("epoch", row, flush=True)
        if vloss < best:
            best = vloss
            torch.save(model.state_dict(), output / "best_weights.pt")
    with (output / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0]); writer.writeheader(); writer.writerows(history)
    model.load_state_dict(torch.load(output / "best_weights.pt", map_location="cpu", weights_only=True))
    return model, history


def choose_blur(val, seed, batch_size):
    chosen, all_scores = {}, {}
    for j, level in enumerate(LEVELS):
        noisy = fixed_noisy(val, level, seed + 1000 + j)
        vals = {}
        for sigma in BLUR_GRID:
            pred = torch.cat([gaussian_blur(b, sigma) for b in noisy.split(batch_size)])
            mse = (pred - val).square().flatten(1).mean(1).numpy()
            vals[str(sigma)] = float(np.mean(-10 * np.log10(np.maximum(mse, 1e-12))))
        chosen[str(level)] = float(max(vals, key=vals.get))
        all_scores[str(level)] = vals
    return chosen, all_scores


def paired_ci(d, seed=2026, replicates=2000):
    g = np.random.default_rng(seed)
    means = np.empty(replicates)
    for i in range(replicates): means[i] = d[g.integers(0, len(d), len(d))].mean()
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def plot_results(history, summary, example_data, output):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.plot([x["epoch"] for x in history], [x["train_mse"] for x in history], marker="o", label="Train")
    ax.plot([x["epoch"] for x in history], [x["validation_mse"] for x in history], marker="o", label="Validation")
    ax.set(xlabel="Epoch", ylabel="Mean squared error", title="Training and validation loss")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(output / "loss.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    for method, color in [("noisy", "#808994"), ("blur", "#e49a3c"), ("autoencoder", "#087e8b")]:
        rows = [x for x in summary if x["method"] == method]
        ax.plot([x["noise_sd"] for x in rows], [x["mean_psnr_db"] for x in rows], marker="o", lw=2.4, label=method.title(), color=color)
    ax.set(xlabel="Gaussian noise standard deviation", ylabel="Mean PSNR (dB; higher is better)", title="Held-out CIFAR-10 denoising")
    ax.set_xticks(LEVELS); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(output / "performance.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.8))
    for i, (label, images, subtitle) in enumerate(example_data):
        for j, (name, arr) in enumerate(zip(("Clean", "Noisy", "Gaussian blur", "Autoencoder"), images)):
            axes[i, j].imshow(np.clip(arr.transpose(1, 2, 0), 0, 1), vmin=0, vmax=1)
            axes[i, j].axis("off")
            axes[i, j].set_title(name if i == 0 else "")
        fig.text(.015, .68 if i == 0 else .25, f"{label}\n{subtitle}", fontsize=9, va="center")
    fig.suptitle("Same held-out input for all methods; noise SD = 0.10", y=.99)
    fig.tight_layout(rect=(.16, 0, 1, .94)); fig.savefig(output / "examples.png", dpi=170); plt.close(fig)


def run(args):
    root, output = Path(args.data_dir), Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    start = time.perf_counter()
    train, val, test, test_ids = load_data(root, args.train_count, args.val_count, args.test_count, args.seed, args.test_offset)
    assert train.shape[1:] == (3, 32, 32) and train.min() >= 0 and train.max() <= 1
    smoke = smoke_check(train, args.seed, output)
    print("smoke", smoke, flush=True)
    model, history = train_model(train, val, args.epochs, args.batch_size, args.seed, output)
    chosen, blur_validation = choose_blur(val, args.seed, args.batch_size)
    print("validation-selected blur", chosen, flush=True)
    # Official test images are evaluated only after the best epoch and blur settings are frozen.
    rows, summary, paired = [], [], []
    example_cache = None
    for j, level in enumerate(LEVELS):
        noisy = fixed_noisy(test, level, args.seed + 2000 + j)
        blur = torch.cat([gaussian_blur(b, chosen[str(level)]) for b in noisy.split(args.batch_size)])
        auto = model_batch(model, noisy, args.batch_size)
        assert auto.shape == test.shape and 0 <= auto.min() and auto.max() <= 1
        per_method = {}
        for method, pred in (("noisy", noisy), ("blur", blur), ("autoencoder", auto)):
            mse, psnr, ssim = scores(test, pred)
            per_method[method] = (mse, psnr, ssim)
            for i, id_ in enumerate(test_ids):
                rows.append({"test_id": int(id_), "noise_sd": level, "method": method,
                             "mse": float(mse[i]), "psnr_db": float(psnr[i]), "ssim": float(ssim[i])})
            summary.append({"noise_sd": level, "method": method, "n": len(test),
                            "mean_mse": float(mse.mean()), "mean_psnr_db": float(psnr.mean()),
                            "mean_ssim": float(ssim.mean())})
        d = per_method["autoencoder"][1] - per_method["blur"][1]
        paired.append({"noise_sd": level, "n": len(d), "mean_psnr_gain_vs_blur_db": float(d.mean()),
                       "ci95_low_db": paired_ci(d, args.seed + j)[0],
                       "ci95_high_db": paired_ci(d, args.seed + j)[1],
                       "autoencoder_win_fraction": float((d > 0).mean())})
        if level == 0.10:
            typical = int(np.argmin(abs(d - np.median(d))))
            weak = int(np.argmin(d))
            example_cache = []
            for label, idx in (("Typical", typical), ("Weakest gain", weak)):
                imgs = [x[idx].numpy() for x in (test, noisy, blur, auto)]
                example_cache.append((f"{label}: test #{int(test_ids[idx])}", imgs, f"AE − blur: {d[idx]:+.2f} dB"))
        print("test", level, [x for x in summary if x["noise_sd"] == level], flush=True)
    for name, data in (("per_image_scores.csv", rows), ("summary.csv", summary), ("paired_differences.csv", paired)):
        with (output / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=data[0]); w.writeheader(); w.writerows(data)
    plot_results(history, summary, example_cache, output)
    # Independent reference check of PSNR and SSIM conventions on one held-out pair.
    x = fixed_noisy(test[:1], 0.10, args.seed + 2001)[0].permute(1, 2, 0).numpy()
    y = test[0].permute(1, 2, 0).numpy()
    manual = -10 * math.log10(float(np.square(x - y).mean()))
    assert abs(manual - peak_signal_noise_ratio(y, x, data_range=1.0)) < 1e-5
    # Save a tiny offline demo fixture and its expected output, independent of CIFAR installation.
    samples = Path("samples"); samples.mkdir(exist_ok=True)
    sample = (test[0].permute(1, 2, 0).numpy() * 255).round().astype("uint8")
    np.save(samples / "clean_sample.npy", sample)
    demo_clean = torch.from_numpy(sample.copy()).permute(2, 0, 1).float().unsqueeze(0) / 255
    demo_noisy = fixed_noisy(demo_clean, 0.10, args.seed + 9900)
    demo_blur = gaussian_blur(demo_noisy, chosen["0.1"])
    demo_auto = model_batch(model, demo_noisy, 1)
    np.savez_compressed(output / "demo_expected.npz", clean=demo_clean.numpy(), noisy=demo_noisy.numpy(),
                        blur=demo_blur.numpy(), autoencoder=demo_auto.numpy())
    config = {"dataset": "CIFAR-10 official Python archive", "dataset_url": "https://www.cs.toronto.edu/~kriz/cifar.html",
              "data_scale": "RGB uint8 / 255 in [0,1]", "seed": args.seed, "test_offset": args.test_offset,
              "split_rule": "NumPy default_rng(seed).permutation(50000): first n_train train, next n_val validation; default_rng(seed+1).permutation(10000): positions test_offset through test_offset+n_test-1 in official test",
              "train_count": len(train), "val_count": len(val), "test_count": len(test), "epochs": args.epochs,
              "batch_size": args.batch_size, "learning_rate": 0.001, "loss": "MSE", "optimizer": "Adam",
              "noise_sd": LEVELS, "blur_grid": BLUR_GRID, "selected_blur_sigma": chosen,
              "blur_validation_psnr_db": blur_validation, "best_epoch": min(history, key=lambda x: x["validation_mse"])["epoch"],
              "parameter_count": sum(p.numel() for p in model.parameters()),
              "device": "CPU", "threads": args.threads, "total_seconds": round(time.perf_counter() - start, 2),
              "torch_version": torch.__version__, "torchvision_version": __import__("torchvision").__version__,
              "numpy_version": np.__version__, "skimage_version": __import__("skimage").__version__,
              "smoke_seconds": smoke["batch_seconds"], "metric_reference_check": "manual PSNR agrees with skimage.metrics.peak_signal_noise_ratio within 1e-5 dB"}
    save_json(output / "config.json", config)
    print("COMPLETED", output / "config.json", "seconds", config["total_seconds"], flush=True)


def demo(args):
    torch.set_num_threads(2)
    output = Path(args.output_dir)
    config = json.loads((output / "config.json").read_text())
    model = Denoiser()
    model.load_state_dict(torch.load(output / "best_weights.pt", map_location="cpu", weights_only=True))
    sample = np.load(Path(args.sample))
    clean = torch.from_numpy(sample.copy()).permute(2, 0, 1).float().unsqueeze(0) / 255
    noisy = fixed_noisy(clean, 0.10, config["seed"] + 9900)
    blur = gaussian_blur(noisy, config["selected_blur_sigma"]["0.1"])
    auto = model_batch(model, noisy, 1)
    expected = np.load(output / "demo_expected.npz")
    for key, arr in (("clean", clean), ("noisy", noisy), ("blur", blur), ("autoencoder", auto)):
        err = float(np.abs(arr.numpy() - expected[key]).max())
        assert err < 2e-5, (key, err)
    fig, axes = plt.subplots(1, 4, figsize=(9.5, 2.7))
    for ax, name, x in zip(axes, ("Clean", "Noisy", "Gaussian blur", "Autoencoder"), (clean, noisy, blur, auto)):
        ax.imshow(x[0].permute(1, 2, 0).numpy()); ax.set_title(name); ax.axis("off")
    fig.tight_layout(); fig.savefig(args.figure, dpi=150); plt.close(fig)
    print("Offline demo verified against saved outputs; figure:", args.figure)


def refresh_figures(args):
    """Recreate plots from frozen outputs; does not train or select a new model."""
    import pandas as pd
    output = Path(args.output_dir)
    config = json.loads((output / "config.json").read_text())
    torch.set_num_threads(config["threads"])
    _, _, test, test_ids = load_data(Path(args.data_dir), config["train_count"], config["val_count"],
                                     config["test_count"], config["seed"], config["test_offset"])
    model = Denoiser()
    model.load_state_dict(torch.load(output / "best_weights.pt", map_location="cpu", weights_only=True))
    noisy = fixed_noisy(test, .10, config["seed"] + 2001)
    blur = torch.cat([gaussian_blur(b, config["selected_blur_sigma"]["0.1"])
                      for b in noisy.split(config["batch_size"])])
    auto = model_batch(model, noisy, config["batch_size"])
    scores_df = pd.read_csv(output / "per_image_scores.csv")
    a = scores_df[(scores_df.noise_sd == .1) & (scores_df.method == "autoencoder")].set_index("test_id").psnr_db
    b = scores_df[(scores_df.noise_sd == .1) & (scores_df.method == "blur")].set_index("test_id").psnr_db
    d = (a - b).reindex(test_ids).to_numpy()
    selected = (("Typical", int(np.argmin(abs(d - np.median(d))))), ("Weakest gain", int(np.argmin(d))))
    examples = []
    for label, idx in selected:
        images = [x[idx].numpy() for x in (test, noisy, blur, auto)]
        examples.append((f"{label}: test #{int(test_ids[idx])}", images, f"AE − blur: {d[idx]:+.2f} dB"))
    history = pd.read_csv(output / "history.csv").to_dict("records")
    summary = pd.read_csv(output / "summary.csv").to_dict("records")
    plot_results(history, summary, examples, output)
    print("Refreshed figures from frozen results and model.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    runp = sub.add_parser("run")
    runp.add_argument("--data-dir", default="data")
    runp.add_argument("--output-dir", default="outputs")
    runp.add_argument("--train-count", type=int, default=5000)
    runp.add_argument("--val-count", type=int, default=1000)
    runp.add_argument("--test-count", type=int, default=1000)
    runp.add_argument("--test-offset", type=int, default=0)
    runp.add_argument("--epochs", type=int, default=8)
    runp.add_argument("--batch-size", type=int, default=128)
    runp.add_argument("--threads", type=int, default=6)
    runp.add_argument("--seed", type=int, default=72)
    demop = sub.add_parser("demo")
    demop.add_argument("--sample", default="samples/clean_sample.npy")
    demop.add_argument("--output-dir", default="outputs")
    demop.add_argument("--figure", default="demo.png")
    figp = sub.add_parser("figures")
    figp.add_argument("--data-dir", default="data")
    figp.add_argument("--output-dir", default="outputs")
    args = p.parse_args()
    if args.command == "run": run(args)
    elif args.command == "demo": demo(args)
    else: refresh_figures(args)
