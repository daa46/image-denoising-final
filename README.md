# Image Denoising: Denali Archer

For CSCI E-89 Deep Learning, I compared a small image denoising network with Gaussian blur and the unchanged noisy image on CIFAR-10. The notebook shows the results from my completed run. `experiment.py` contains the full training code.

## Offline demo from the ZIP (no CIFAR-10 required)

Create a Python 3.10 environment, install `requirements.txt`, and run `python experiment.py demo` in the extracted project folder. It loads the saved model and sample image, checks the results against `outputs/demo_expected.npz`, and writes `demo.png`. You do not need to edit any paths.

## Full experiment

Download the official CIFAR-10 Python archive from https://www.cs.toronto.edu/~kriz/cifar.html into `data/cifar-10-python.tar.gz` and extract it there. Verify MD5 `c58f30108f718f92721af3b95e74349a`.

Run: `python experiment.py run --train-count 20000 --val-count 2000 --test-count 2000 --test-offset 2000 --epochs 25 --batch-size 128 --threads 6`.

To regenerate the separate salt-and-pepper experiment after training, run `python generalization.py`. Both models use the same held-out subset. The network weights and blur setting stay fixed.

The full dataset is too large for the ZIP, so I included a small sample, the saved model, scores, settings and figures. The pilot run settings and scores are in `outputs/exploratory/`. I used different test images for those pilots and the final evaluation. My tested software versions are in `outputs/config.json`.

With the full CIFAR-10 data in place, run `python verify_results.py` to check saved scores and confirm the pilot and final test images do not overlap. The result is in `outputs/verification.json`.

## Video links

- Short presentation: https://youtu.be/blfQabKkZI8
- Full walkthrough: https://youtu.be/-H6un_-C8fw
