"""Build and execute the results notebook from a completed experiment."""
import json
import os
import sys
from pathlib import Path

import nbformat as nbf
import nbconvert
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def build(root: Path, output: Path, short_url: str, long_url: str):
    output.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook()
    cells = []
    def md(s): cells.append(nbf.v4.new_markdown_cell(s))
    def code(s): cells.append(nbf.v4.new_code_cell(s))
    md("# Image Denoising: Restore Noisy Images\n**Denali Archer · CSCI E-89 Deep Learning · Fall 2026**")
    md("## 1. Research question and reproducibility\nCan a small network clean up noisy images better than leaving them alone or using Gaussian blur? I tried Gaussian noise at SD 0.05, 0.10 and 0.20 after scaling pixels to [0, 1]. To rerun the full experiment, install `requirements.txt` with Python 3.10, download the [official CIFAR-10 Python archive](https://www.cs.toronto.edu/~kriz/cifar.html) into `data/`, check its MD5 (`c58f30108f718f92721af3b95e74349a`), extract it there, and run the command printed below. The code does not download data for you. Earlier pilot runs used different test images; I kept the final test set separate. This notebook can run offline from the saved results in the ZIP.")
    code("""from pathlib import Path
import sys, json, pandas as pd, numpy as np
from IPython.display import display, Image
ROOT = Path.cwd() if (Path.cwd()/'outputs/config.json').exists() else Path.cwd().parent
assert (ROOT/'outputs/config.json').exists(), 'Run from the extracted project root or submission/ directory.'
sys.path.insert(0, str(ROOT))
config = json.loads((ROOT/'outputs/config.json').read_text())
summary = pd.read_csv(ROOT/'outputs/summary.csv')
paired = pd.read_csv(ROOT/'outputs/paired_differences.csv')
history = pd.read_csv(ROOT/'outputs/history.csv')
print('Device:',config['device'],'| Train/validation/test:',config['train_count'],config['val_count'],config['test_count'])
print('Seed:',config['seed'],'| Epochs:',config['epochs'],'| Best epoch:',config['best_epoch'])
print('Measured total seconds:',config['total_seconds'])
print('Reproduce: python experiment.py run --train-count {train_count} --val-count {val_count} --test-count {test_count} --test-offset {test_offset} --epochs {epochs} --batch-size {batch_size} --threads {threads}'.format(**config))
print('Then run: python generalization.py and python verify_results.py')""")
    md("## 2. Dataset and data split\nCIFAR-10 has 50,000 training and 10,000 test images. I used a fixed random seed to choose training, validation and final test images. The exact rule and counts are in `outputs/config.json`. I did not use the class labels. Training got fresh noise in each batch; validation and testing used fixed noise. At each noise level, every method got the same noisy image.")
    code("print(config['split_rule']); print('Noise SDs:',config['noise_sd']); print('Blur grid:',config['blur_grid'])")
    md("## 3. Model architecture and training\nThe encoder changes a **3×32×32** image into **24×32×32**, **48×16×16**, then **64×8×8** features. The decoder brings it back to image size and predicts a correction. Shortcuts carry detail around the smaller middle layer, and the noisy input is added back before the result is clipped to [0, 1]. The network sees no clean image or class label at test time. The full code is in `experiment.py`. I trained with RGB mean squared error and Adam at learning rate 0.001, then saved the model from the best validation epoch. Lecture 13 introduces denoising autoencoders (slides 40 to 42). My HW06 used a different grayscale MNIST model; I did not reuse its model or results here.")
    code("""from experiment import Denoiser
model = Denoiser()
assert sum(p.numel() for p in model.parameters()) == config['parameter_count']
print(model)
print('Trainable parameters:',config['parameter_count'])
print('Smoke test:', json.loads((ROOT/'outputs/smoke.json').read_text()))""")
    code("display(Image(data=(ROOT/'outputs/loss.png').read_bytes()))")
    md("## 4. Blur baseline selection\nThe blur width controls how much smoothing we apply; it is different from the amount of noise I added. I tried a small set of widths and picked the best one for each known noise level using validation images only. I trained one network across all three noise levels without giving it a noise-level label.")
    code("print('Validation-selected blur SD:',config['selected_blur_sigma']); display(pd.DataFrame(config['blur_validation_psnr_db']).T.round(3))")
    md("## 5. Measured test results\nI measured MSE (lower is better), PSNR in dB (higher) and SSIM (higher) for each image. I calculated PSNR per image before averaging it, and checked my formula against scikit-image. For SSIM, I used `data_range=1` and the RGB channel axis. Each model-versus-blur difference compares the *same noisy test image*. The 95% intervals come from resampling test image IDs. They describe this test set, not every possible photo.")
    code("display(summary.round(4)); display(paired.round(4)); print(config['metric_reference_check'])")
    code("display(Image(data=(ROOT/'outputs/performance.png').read_bytes()))")
    md("## 6. Visual comparison of results\nAt SD 0.10, the top row is near the middle of the model-versus-blur results. The bottom row has the model's smallest gain. The labels give the official CIFAR-10 test IDs. Each row starts with the same clean and noisy image. Blur can smooth away texture, and the network can soften fine detail too. The scores help, but these tiny images are worth looking at directly.")
    code("display(Image(data=(ROOT/'outputs/examples.png').read_bytes()))")
    md("## 7. Salt-and-pepper noise test\nAfter finishing the Gaussian test, I gave each pixel a 5% chance of turning black and a 5% chance of turning white across all color channels. I kept the model and blur setting fixed; blur uses the width chosen for Gaussian SD 0.10. These salt-and-pepper results are separate from the Gaussian results.")
    code("display(pd.read_csv(ROOT/'outputs/salt_pepper_summary.csv').round(4)); display(Image(data=(ROOT/'outputs/salt_pepper.png').read_bytes()))")
    md("## 8. Offline demonstration\nThe ZIP includes a saved model and one clean test image. This cell adds fixed noise, runs blur and the network, and checks all four images against my saved run. It needs no dataset download or retraining.")
    code("""import torch
from experiment import fixed_noisy, gaussian_blur, model_batch
torch.set_num_threads(2)
model.load_state_dict(torch.load(ROOT/'outputs/best_weights.pt', map_location='cpu', weights_only=True))
sample = np.load(ROOT/'samples/clean_sample.npy')
clean = torch.from_numpy(sample.copy()).permute(2,0,1).float().unsqueeze(0)/255
noisy = fixed_noisy(clean, 0.10, config['seed']+9900)
blur = gaussian_blur(noisy, config['selected_blur_sigma']['0.1'])
auto = model_batch(model, noisy, 1)
expected = np.load(ROOT/'outputs/demo_expected.npz')
for name, tensor in [('clean',clean),('noisy',noisy),('blur',blur),('autoencoder',auto)]:
    error = np.max(np.abs(tensor.numpy()-expected[name]))
    assert error < 2e-5, (name,error)
print('Offline demo matches saved run.')
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1,4,figsize=(11,3))
for ax,title,tensor in zip(axs,['Clean','Noisy','Gaussian blur','Autoencoder'],[clean,noisy,blur,auto]):
    ax.imshow(tensor[0].permute(1,2,0).detach().numpy()); ax.set_title(title); ax.axis('off')
# Save explicitly because experiment.py uses the noninteractive Agg backend.
from io import BytesIO
fig.tight_layout()
with BytesIO() as buffer:
    fig.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    display(Image(data=buffer.getvalue(), format='png'))""")
    md(f"## 9. Conclusions and future work\nOn the Gaussian-noise tests, the network did better than tuned blur on every image I scored at all three noise levels. This was encouraging, since blur is a simple method that I had tuned using validation images. The separate salt-and-pepper test told a different story: blur did better there. That result helped me see that doing well on one kind of noise does not mean the model will handle another kind equally well. There are other limits too. I used small CIFAR-10 images with noise I added myself, and I tested one final network design. The individual scores are saved in `outputs/per_image_scores.csv`, so the averages can be checked. If I took this further, I would try larger images and real camera noise before making any claim about everyday photos.\n\n**Sources:** course Lecture 13, *Image Generation Models*, slides 40 to 42; my HW06 Problem 5 (course background, no model or results reused); [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html) and [Krizhevsky (2009), *Learning Multiple Layers of Features from Tiny Images*](https://cave.cs.toronto.edu/kriz/learning-features-2009-TR.pdf); PyTorch and torchvision APIs; Wang et al., “Image quality assessment: from error visibility to structural similarity,” IEEE TIP 2004 (SSIM); scikit-image metrics.\n\n**Short video:** {short_url}  \n**Long video:** {long_url}")
    nb.cells = cells
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}}
    spec = root / "kernelspecs/kernels/denoising"
    spec.mkdir(parents=True, exist_ok=True)
    (spec / "kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                                              "display_name": "Image Denoising (Python 3)", "language": "python",
                                              "env": {"MPLCONFIGDIR": str(root / ".mplconfig")}}))
    # The selected Python may share packages with another environment; locate
    # nbconvert's installed templates as well as this project's kernelspec.
    template_root = next((base / "share/jupyter" for base in Path(nbconvert.__file__).resolve().parents
                          if (base / "share/jupyter/nbconvert/templates/lab").is_dir()), None)
    paths = [str(root / "kernelspecs")]
    if template_root is not None:
        paths.append(str(template_root))
    os.environ["JUPYTER_PATH"] = os.pathsep.join(paths)
    for name, path in (("JUPYTER_RUNTIME_DIR", root / ".jupyter_runtime"), ("IPYTHONDIR", root / ".ipython")):
        path.mkdir(exist_ok=True)
        os.environ[name] = str(path)
    nb = NotebookClient(nb, timeout=600, kernel_name="denoising", resources={"metadata": {"path": str(root)}}).execute()
    demo = next(cell for cell in nb.cells if cell.cell_type == "code" and "Offline demo matches saved run." in cell.source)
    assert any(o.get("data", {}).get("image/png") for o in demo.outputs), "The offline demo must display its image."
    ipynb = output / "ImageDenoising_ArcherDenali.ipynb"
    nbf.write(nb, ipynb)
    exporter = HTMLExporter()
    exporter.exclude_input = False
    html, _ = exporter.from_notebook_node(nb)
    (output / "ImageDenoising_ArcherDenali.html").write_text(html)
    assert not any(out.get("output_type") == "error" for cell in nb.cells for out in cell.get("outputs", []))
    assert "data:image/png;base64" in html
    return ipynb
