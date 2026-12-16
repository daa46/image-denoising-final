"""Generate Canvas files from measured outputs; never retrains the model.

URL update: python build_submission.py --short-url URL --long-url URL
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PPTColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches as PInches, Pt as PPt

from make_notebook import build as build_notebook

ROOT = Path(__file__).resolve().parent
STEM = "ImageDenoising_ArcherDenali"
TITLE = "Image Denoising: Restore Noisy Images"
NAME = "Denali Archer"
NAVY, TEAL = RGBColor(20, 45, 69), RGBColor(3, 119, 134)


def set_file_properties(file, title):
    properties = file.core_properties
    properties.author = NAME
    properties.last_modified_by = NAME
    properties.title = title
    properties.comments = ""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    properties.created = now
    properties.modified = now


def read_results():
    config = json.loads((ROOT / "outputs/config.json").read_text())
    with (ROOT / "outputs/summary.csv").open() as f: summary = list(csv.DictReader(f))
    with (ROOT / "outputs/paired_differences.csv").open() as f: paired = list(csv.DictReader(f))
    def s(level, method):
        return next(r for r in summary if abs(float(r["noise_sd"]) - level) < 1e-8 and r["method"] == method)
    def p(level): return next(r for r in paired if abs(float(r["noise_sd"]) - level) < 1e-8)
    return config, s, p


def smallest_gaussian_gain(level):
    with (ROOT / "outputs/per_image_scores.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if abs(float(r["noise_sd"]) - level) < 1e-8]
    blur = {r["test_id"]: float(r["psnr_db"]) for r in rows if r["method"] == "blur"}
    return min(float(r["psnr_db"]) - blur[r["test_id"]] for r in rows if r["method"] == "autoencoder")


def set_doc_style(doc):
    sec = doc.sections[0]
    sec.top_margin = Inches(.72); sec.bottom_margin = Inches(.68)
    sec.left_margin = Inches(.78); sec.right_margin = Inches(.78)
    sec.header_distance = Inches(.34); sec.footer_distance = Inches(.34)
    style = doc.styles["Normal"]
    style.font.name = "Aptos"; style.font.size = Pt(10)
    style.paragraph_format.space_after = Pt(6)
    for name, size in (("Title", 20), ("Heading 1", 15), ("Heading 2", 11.5)):
        st = doc.styles[name]; st.font.name = "Aptos Display"; st.font.size = Pt(size); st.font.color.rgb = NAVY
    sec.header.paragraphs[0].text = f"{NAME}  |  {TITLE}"
    sec.header.paragraphs[0].style = "Caption"
    sec.header.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT


def add_page_number(doc):
    p = doc.sections[0].footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p.add_run("Denali Archer  ·  Page ")
    field = OxmlElement("w:fldSimple"); field.set(qn("w:instr"), "PAGE")
    p._p.append(field)


def abstract_paragraphs(config, s, p, short_url, long_url):
    a1, b1, n1 = (s(.10, m) for m in ("autoencoder", "blur", "noisy"))
    a2, b2 = s(.20, "autoencoder"), s(.20, "blur")
    d1, d2 = p(.10), p(.20)
    all_won = all(float(p(level)["autoencoder_win_fraction"]) == 1.0 for level in (.05, .10, .20))
    conclusion = "The network had higher PSNR than blur on every scored Gaussian image and the separate salt-and-pepper test favored blur." if all_won else "The network's Gaussian gains varied by image; the separate salt-and-pepper test favored blur."
    return [
        ("Problem and question", "Can a small neural network restore noisy natural images better than leaving them noisy or applying a tuned Gaussian blur? I tested this at three synthetic noise levels, with the same corrupted images and clean targets for every method."),
        ("Data and method", f"I used public 32×32 color images from CIFAR-10 (https://www.cs.toronto.edu/~kriz/cifar.html), scaled to [0, 1]. There were {config['train_count']:,} training, {config['val_count']:,} validation and {config['test_count']:,} test images. My final test images were separate from those used in pilot runs. I trained one small convolutional autoencoder with fresh Gaussian noise at SD 0.05, 0.10 and 0.20. I picked the saved model and blur settings using validation images before testing."),
        ("Measured results", f"At SD 0.10, average PSNR was {float(n1['mean_psnr_db']):.2f} dB for the noisy input, {float(b1['mean_psnr_db']):.2f} dB for blur and {float(a1['mean_psnr_db']):.2f} dB for the autoencoder (n={config['test_count']:,}). The model led blur by {float(d1['mean_psnr_gain_vs_blur_db']):+.2f} dB on average (95% bootstrap interval {float(d1['ci95_low_db']):+.2f} to {float(d1['ci95_high_db']):+.2f}). At SD 0.20, the lead was {float(d2['mean_psnr_gain_vs_blur_db']):+.2f} dB. {conclusion}"),
        ("Use, benefit and limits", "Denoising can make small images easier to inspect. The network learns from examples; Gaussian blur is simpler and faster. I tested synthetic noise on a subset of CIFAR-10, so these results do not tell us how well it would work on real camera photos. I also looked at the images because a higher score can still hide lost detail."),
        ("Working demo", "The ZIP includes the saved model and one test image. The offline demo loads them, adds fixed noise, compares all methods, and checks the output against my saved run without retraining."),
        ("Videos", f"2-minute video: {short_url}\n15-minute video: {long_url}"),
    ]


def add_abstract(doc, config, s, p, short_url, long_url):
    doc.add_heading(TITLE, 0)
    by = doc.add_paragraph(f"{NAME}  ·  Harvard Extension School  ·  CSCI E-89 Deep Learning  ·  Fall 2026")
    by.style = "Subtitle"
    for heading, content in abstract_paragraphs(config, s, p, short_url, long_url):
        h = doc.add_paragraph(); h.style = "Heading 2"; h.add_run(heading)
        if heading == "Videos": h.paragraph_format.space_before = Pt(96)
        doc.add_paragraph(content)


def make_docs(output, config, s, p, short_url, long_url):
    with (ROOT / "outputs/salt_pepper_summary.csv").open() as f: salt = {r["method"]: r for r in csv.DictReader(f)}
    abstract = Document(); set_doc_style(abstract)
    set_file_properties(abstract, TITLE + " - Abstract")
    add_abstract(abstract, config, s, p, short_url, long_url)
    abstract.save(output / f"{STEM}.docx")
    doc = Document(); set_doc_style(doc); add_page_number(doc)
    set_file_properties(doc, TITLE + " - Report")
    add_abstract(doc, config, s, p, short_url, long_url)
    doc.add_page_break()
    doc.add_heading("Reproducible tutorial", 0)
    doc.add_heading("1. Research question and design", 1)
    doc.add_paragraph("I compared the network with two simple choices: leave the image noisy or smooth it with Gaussian blur. At each noise level, all three methods saw the same noisy image and were scored against the same clean image. I tested an image restoration idea on small pictures with synthetic noise.")
    doc.add_heading("2. Data, setup and exact commands", 1)
    doc.add_paragraph(f"I used the CIFAR-10 Python files from https://www.cs.toronto.edu/~kriz/cifar.html. The archive MD5 is c58f30108f718f92721af3b95e74349a. I chose {config['train_count']:,} training and {config['val_count']:,} validation images from the official 50,000-image training split, then {config['test_count']:,} images from the official 10,000-image test split. The exact selection rule is: {config['split_rule']}. I scaled RGB pixel values to [0, 1] and did not use the labels.")
    doc.add_paragraph("On a machine with Python 3.10, create a virtual environment and install requirements.txt. Download the official CIFAR-10 Python archive into data/, check its MD5, and extract it in data/. Run these commands from the extracted project root. Stop if the checksum fails.")
    for line in ["python3.10 -m venv .venv", ".venv/bin/python -m pip install -r requirements.txt", "mkdir -p data && curl -L -o data/cifar-10-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", "echo 'c58f30108f718f92721af3b95e74349a  data/cifar-10-python.tar.gz' | md5sum -c -", "tar -xzf data/cifar-10-python.tar.gz -C data", f".venv/bin/python experiment.py run --train-count {config['train_count']} --val-count {config['val_count']} --test-count {config['test_count']} --test-offset {config['test_offset']} --epochs {config['epochs']} --batch-size {config['batch_size']} --threads {config['threads']}", ".venv/bin/python generalization.py", ".venv/bin/python verify_results.py", ".venv/bin/python experiment.py demo"]:
        para = doc.add_paragraph(line); para.style = "No Spacing"
        for run in para.runs: run.font.name = "Consolas"; run.font.size = Pt(8)
    doc.add_paragraph(f"Tested here on CPU, {config['threads']} threads, PyTorch {config['torch_version']}, torchvision {config['torchvision_version']}, NumPy {config['numpy_version']} and scikit-image {config['skimage_version']}. End-to-end runtime: {config['total_seconds']:.1f} seconds. The data archive is excluded from the submission; the included sample and weights run offline.")
    doc.add_heading("3. Architecture and learning", 1)
    doc.add_paragraph("Lecture 13 covers denoising autoencoders (slides 40 to 42). In HW06 Problem 5, I used dropout noise on grayscale MNIST with a Lab 6 model. For this project, I built a new color-image model and tested it at three Gaussian noise levels. The HW06 model and results were not reused.")
    doc.add_paragraph(f"The encoder changes a 3×32×32 image into 24×32×32, then 48×16×16, then 64×8×8 features. The decoder brings it back to image size and predicts a three-color correction. Shortcuts help keep detail from the noisy input. The output stays in [0, 1]. The network has {config['parameter_count']:,} trainable parameters. I trained one model with fresh noise at SD 0.05, 0.10 or 0.20 for each sample. I used Adam, RGB mean squared error, learning rate 0.001, {config['epochs']} epochs and batch size {config['batch_size']}. The best validation result came at epoch {config['best_epoch']}.")
    doc.add_paragraph(f"Before the full run, I checked that one training step changed the weights, the outputs stayed in range, and saved weights loaded correctly. I timed a batch and the first epoch to plan the CPU run. My first pilot model scored 21.09 dB at SD 0.10 versus 24.98 dB for blur (1,000 images). Adding a shortcut raised it to 23.53 dB, while blur scored 24.99 dB (2,000 images). I used those pilots to improve the design. Their settings and scores are in outputs/exploratory/. The final {config['test_count']:,} test images start at position {config['test_offset']} in the seeded test order and do not overlap the pilot images. I scored them after choosing the model and blur settings.")
    doc.add_picture(str(ROOT / "outputs/loss.png"), width=Inches(5.8))
    doc.add_paragraph("Figure 1. Training and fixed-validation MSE by epoch; lower is better.", style="Caption")
    doc.add_heading("4. Baseline tuning and metrics", 1)
    selected = "; ".join(f"noise SD {level:.2f} → width {config['selected_blur_sigma'][str(level)]}" for level in (.05, .10, .20))
    doc.add_paragraph(f"I tried Gaussian blur widths of {', '.join(map(str,config['blur_grid']))} pixels. Validation PSNR selected {selected}. Blur width controls smoothing; it is different from the amount of noise added. I used a preset blur width for each known noise level. The network was not told the noise level, and both methods saw the same noisy image.")
    doc.add_paragraph("For each image, MSE is the average squared pixel error across all colors. PSNR = −10 log10(MSE), in dB. I calculated SSIM with data_range=1 and the RGB channel axis. I calculated PSNR for each image before averaging it, and checked the formula against scikit-image. The 95% intervals come from resampling test image IDs 2,000 times at each noise level. Higher PSNR and SSIM, and lower MSE, are better.")
    doc.add_page_break()
    doc.add_heading("5. Held-out results", 1)
    table = doc.add_table(rows=1, cols=5); table.style = "Light Shading Accent 1"
    for cell, label in zip(table.rows[0].cells, ["Noise SD", "Method", "MSE", "PSNR dB", "SSIM"]): cell.text = label
    for level in (.05,.10,.20):
        for method in ("noisy","blur","autoencoder"):
            row = s(level,method)
            for cell, value in zip(table.add_row().cells,[f"{level:.2f}",method,f"{float(row['mean_mse']):.4f}",f"{float(row['mean_psnr_db']):.2f}",f"{float(row['mean_ssim']):.3f}"]): cell.text=value
    doc.add_paragraph(f"Each row averages {config['test_count']:,} distinct held-out images. The paired autoencoder-minus-blur PSNR differences are " + "; ".join(f"SD {level:.2f}: {float(p(level)['mean_psnr_gain_vs_blur_db']):+.2f} dB (95% bootstrap {float(p(level)['ci95_low_db']):+.2f}, {float(p(level)['ci95_high_db']):+.2f})" for level in (.05,.10,.20)) + ". Negative values favor blur. Individual-image outcomes are in outputs/per_image_scores.csv.")
    doc.add_picture(str(ROOT / "outputs/performance.png"), width=Inches(5.8))
    doc.add_paragraph("Figure 2. Mean PSNR on the official held-out test subset, by noise severity.", style="Caption")
    doc.add_heading("6. Visual inspection and offline demo", 1)
    doc.add_paragraph("Figure 3 shows the same clean and noisy image in every method's column. At SD 0.10, the first example is near the middle of the model-versus-blur results; the second has the model's smallest gain. Their test image IDs are on the figure. Blur can remove texture along with noise, so I looked for sharpness and leftover speckle as well as checking the scores.")
    doc.add_picture(str(ROOT / "outputs/examples.png"), width=Inches(6.2))
    doc.add_paragraph("Figure 3. Fixed held-out images: clean, noisy, Gaussian blur and network output.", style="Caption")
    doc.add_paragraph("Run python experiment.py demo from the extracted ZIP. This loads the best weights and bundled held-out sample, adds fixed Gaussian noise, applies the selected blur and model, checks arrays against outputs/demo_expected.npz, and writes demo.png. It needs neither the full CIFAR-10 dataset nor retraining. The executed notebook repeats this check with visible output.")
    doc.add_heading("7. Separate salt-and-pepper generalization test", 1)
    doc.add_paragraph(f"After finishing the Gaussian experiment, I gave each pixel in the same test set a 5% chance of turning black and a 5% chance of turning white across all color channels. I kept the model and blur setting fixed. Average PSNR was {float(salt['corrupt']['mean_psnr_db']):.2f} dB for the noisy input, {float(salt['gaussian_blur']['mean_psnr_db']):.2f} dB for blur and {float(salt['autoencoder']['mean_psnr_db']):.2f} dB for the network (n={config['test_count']:,}). I report this separately because it is a different kind of noise.")
    doc.add_picture(str(ROOT / "outputs/salt_pepper.png"), width=Inches(5.8))
    doc.add_paragraph("Figure 4. Fixed salt-and-pepper corruption; weights and blur were unchanged.", style="Caption")
    doc.add_page_break()
    doc.add_heading("8. What worked, what failed, and limitations", 1)
    doc.add_paragraph(f"The training run, saved model, fixed test noise, scoring and offline demo all worked. My first pilot lost detail, and a second pilot still struggled at higher noise. That led me to add shortcuts in the final model. At SD 0.10, the final network beat tuned blur on {100*float(p(.10)['autoencoder_win_fraction']):.1f}% of test images, although its smallest lead was only {smallest_gaussian_gain(.10):+.2f} dB. Blur won the separate salt-and-pepper test. The model was trained for Gaussian noise, so I would test it again before using it on another kind of noise. I also tested one seed, a small set of blur widths and small images. Real photos and larger images need their own tests. Blur is quick; the network takes time to train.")
    doc.add_heading("9. Independent checks and how to reproduce", 1)
    doc.add_paragraph("After training, verify_results.py recalculated 45 saved scores with scikit-image. It also checked the summary averages, model-versus-blur differences, valid numbers and the separation between pilot and final test images. All checks passed; outputs/verification.json records the result. I ran the notebook in a fresh local kernel using the saved results. I also extracted the ZIP and ran its offline demo without the full dataset. The HTML includes the figures and has no notebook errors. I did not repeat the full 25-epoch training run on a second machine.")
    doc.add_paragraph("Section 2 gives the full training commands. For a quick demo, extract the ZIP, install requirements.txt with Python 3.10, and run python experiment.py demo. To check the saved scores against CIFAR-10, put the official dataset in data/ and run python verify_results.py. The seed, data selection rule, blur widths, best epoch, library versions and runtime are in outputs/config.json.")
    doc.add_heading("10. References and video links", 1)
    doc.add_paragraph("Course background: Djordjevic, Lecture 13, 'Image Generation Models,' slides 40 to 42; my HW06 Problem 5. Dataset: Krizhevsky, A. (2009), 'Learning Multiple Layers of Features from Tiny Images,' https://cave.cs.toronto.edu/kriz/learning-features-2009-TR.pdf; CIFAR-10 download, https://www.cs.toronto.edu/~kriz/cifar.html. Methods: PyTorch and torchvision documentation, https://pytorch.org/docs/; Wang et al., 2004, 'Image quality assessment: from error visibility to structural similarity,' IEEE Transactions on Image Processing; scikit-image metrics documentation, https://scikit-image.org/docs/stable/api/skimage.metrics.html.")
    doc.add_paragraph(f"2-minute video: {short_url}\n15-minute video: {long_url}")
    doc.save(output / f"{STEM}_report.docx")


def add_text(slide, text, left, top, width, height, size=20, bold=False, color=(20,45,69), align=None):
    box = slide.shapes.add_textbox(PInches(left), PInches(top), PInches(width), PInches(height))
    tf = box.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = text
    if align: p.alignment = align
    for run in p.runs:
        run.font.name = "Aptos"; run.font.size = PPt(size); run.font.bold = bold; run.font.color.rgb = PPTColor(*color)
    return box


def make_slides(output, config, s, p, short_url, long_url):
    with (ROOT / "outputs/salt_pepper_summary.csv").open() as f: salt = {r["method"]: r for r in csv.DictReader(f)}
    # The original template is local. A fresh clone has the already formatted title in submission/.
    template = next((f for f in (ROOT / "FinalProject_PPT_Template_e89.pptx",
                                 ROOT / "sources" / "FinalProject_PPT_Template_e89.pptx",
                                 ROOT / "submission" / f"{STEM}.pptx") if f.is_file()), None)
    if template is None:
        raise FileNotFoundError("Provide the course PowerPoint template or the committed presentation.")
    prs = Presentation(str(template))
    set_file_properties(prs, TITLE + " - Presentation")
    # Preserve the title slide and rebuild the remaining slides from the saved data.
    for sid in list(prs.slides._sldIdLst)[1:]:
        prs.part.drop_rel(sid.rId); prs.slides._sldIdLst.remove(sid)
    first = prs.slides[0]
    for shape in first.shapes:
        if not shape.has_text_frame: continue
        for para in shape.text_frame.paragraphs:
            for run in para.runs:
                if run.text == " Your ":
                    run.text = " " + TITLE
                    run.font.size = PPt(25)
                elif run.text == "Topic Name":
                    run.text = ""
                else:
                    run.text = run.text.replace("Your Last Name, Your First Name", "Archer, Denali").replace("@Your Name", "Denali Archer")
    blank = prs.slide_layouts[6]
    W, H = prs.slide_width / 914400, prs.slide_height / 914400
    def slide(title, subtitle=""):
        sl = prs.slides.add_slide(blank)
        sl.background.fill.solid(); sl.background.fill.fore_color.rgb = PPTColor(255,255,255)
        add_text(sl,title,.55,.35,W-1.1,.55,28,True)
        if subtitle: add_text(sl,subtitle,.57,.95,W-1.14,.5,14,False,(80,93,105))
        add_text(sl,f"CSCI E-89  ·  Denali Archer                                      {len(prs.slides)}",.55,H-.38,W-1.1,.24,9,False,(100,110,120))
        return sl
    def bullets(sl, items, top=1.6, size=21):
        y=top
        for item in items:
            add_text(sl,"•  "+item,.85,y,W-1.7,.65,size,False)
            y+=.77
    def pic(sl,path,left,top,width): sl.shapes.add_picture(str(path),PInches(left),PInches(top),width=PInches(width))
    sl=slide("The question","Can a compact neural denoiser beat Gaussian blur?")
    bullets(sl,["Same noisy CIFAR-10 images for every method", "Three Gaussian noise levels: 0.05, 0.10, 0.20", "One learned model; blur tuned only on validation data"])
    sl=slide("Data and split","Public 32×32 RGB CIFAR-10 images")
    bullets(sl,[f"{config['train_count']:,} train · {config['val_count']:,} validation · {config['test_count']:,} official test", "Fixed random selection; class labels not used", "Pixel scale [0, 1]; clean images are the targets"])
    sl=slide("Fair comparison","Every method sees the same noisy test image")
    bullets(sl,["Noisy input: do nothing", "Gaussian blur: tuned using validation images", "Network: trained on fresh noise across all levels", "I kept the final test images separate until settings were chosen"],size=19)
    sl=slide("Residual autoencoder",f"A small network with {config['parameter_count']:,} trainable parameters")
    bullets(sl,["Encoder: 3×32×32 → 24×32×32 → 48×16×16", "Spatial bottleneck: 64×8×8", "Decoder predicts a 3-channel correction", "Skip features and noisy-image shortcut preserve detail"],size=19)
    sl=slide("Training","Adam + RGB mean squared error")
    pic(sl, ROOT/"outputs/loss.png", 1.3,1.45,min(W-2.6,7.6))
    add_text(sl,f"Best saved model: epoch {config['best_epoch']} of {config['epochs']}",.8,H-1.05,W-1.6,.4,17)
    sl=slide("Gaussian blur is tuned","Blur strength is different from the amount of noise added")
    bullets(sl,["Candidate widths: "+", ".join(map(str,config['blur_grid'])),"Chosen on validation PSNR: "+" · ".join(f"noise {lv:.2f} → blur {config['selected_blur_sigma'][str(lv)]}" for lv in (.05,.1,.2)),"Blur knows the evaluation severity; the model does not receive a severity label"],size=18)
    sl=slide("Test results","Mean PSNR (dB; higher is better)")
    headers=["Noise SD","Noisy","Blur","Autoencoder","AE − blur"]
    xs=[.55,1.9,3.35,4.9,7.35]
    for x,h in zip(xs,headers): add_text(sl,h,x,1.7,2,.45,18,True)
    for i,lv in enumerate((.05,.10,.20)):
        vals=[f"{lv:.2f}",f"{float(s(lv,'noisy')['mean_psnr_db']):.2f}",f"{float(s(lv,'blur')['mean_psnr_db']):.2f}",f"{float(s(lv,'autoencoder')['mean_psnr_db']):.2f}",f"{float(p(lv)['mean_psnr_gain_vs_blur_db']):+.2f}"]
        for x,v in zip(xs,vals): add_text(sl,v,x,2.35+i*.75,2,.5,20)
    add_text(sl,f"n = {config['test_count']:,} held-out images per severity; paired differences",.7,5.4,W-1.4,.5,16,False,(80,93,105))
    sl=slide("Performance changes with noise","The same three methods at each severity")
    pic(sl,ROOT/"outputs/performance.png",1.1,1.4,min(W-2.2,8.2))
    sl=slide("Look at the images","A typical example and the network's smallest lead at SD 0.10")
    pic(sl,ROOT/"outputs/examples.png",.45,1.5,min(W-.9,10.8))
    sl=slide("What metrics miss","A better number can still mean softened texture")
    bullets(sl,["PSNR and SSIM compare pixels and local structure", "Look for remaining speckle and lost edges", f"Smallest paired difference at SD 0.10: {smallest_gaussian_gain(.10):+.2f} dB", "Blur wins on the separate salt-and-pepper test"],size=19)
    sl=slide("Offline working demo","No dataset download or retraining required")
    pic(sl,ROOT/"outputs/demo.png",.7,1.65,min(W-1.4,8.6))
    add_text(sl,"Saved model + one image → add noise → compare four images → check results",.7,5.15,W-1.4,.7,17)
    sl=slide("What I learned","A working baseline matters")
    bullets(sl,["My first two pilot models lost detail", "I added shortcuts and trained the final model longer", "I used different images for the final test", "Limits: synthetic noise, small images, one seed"],size=18)
    sl=slide("Takeaway and next steps","What I would test next")
    bullets(sl,["The notebook and HTML show the scores and image examples", "For real photos, test camera noise and larger images", "CIFAR-10: cs.toronto.edu/~kriz/cifar.html"],size=18)
    sl=slide("A different kind of noise","I tried salt-and-pepper noise without retraining")
    pic(sl,ROOT/"outputs/salt_pepper.png",.8,1.5,min(W-1.6,8.4))
    add_text(sl,"Mean PSNR:  " + "   ·   ".join(f"{name} {float(salt[key]['mean_psnr_db']):.2f} dB" for name,key in (("Input","corrupt"),("Blur","gaussian_blur"),("Network","autoencoder"))),.65,5.25,W-1.3,.75,15)
    sl=slide("Presentation videos")
    add_text(sl,"2-minute presentation",.9,1.8,W-1.8,.45,21,True)
    add_text(sl,short_url,.9,2.35,W-1.8,.8,18)
    add_text(sl,"15-minute walkthrough",.9,3.55,W-1.8,.45,21,True)
    add_text(sl,long_url,.9,4.1,W-1.8,.8,18)
    prs.save(output/f"{STEM}.pptx")
    return len(prs.slides)


def make_prep(config, s, p):
    prep=ROOT/"presentation"; prep.mkdir(exist_ok=True)
    a,b,n=(s(.1,m) for m in ("autoencoder","blur","noisy"))
    gain=float(p(.1)["mean_psnr_gain_vs_blur_db"])
    (prep/"short_narration.md").write_text(f"""# Two-minute core narration (record this version)

**0:00-0:15 · slides 1-2.** I’m Denali Archer. My question is whether a compact neural network can restore noisy images better than leaving them noisy or using Gaussian blur.

**0:15-0:35 · slide 3.** I used public CIFAR-10 pictures, 32 by 32 pixels. I trained on {config['train_count']:,} images, selected on {config['val_count']:,} validation images, and held out {config['test_count']:,} official test images. Each method got the exact same corrupted input.

**0:35-0:55 · slide 5.** The model is a small convolutional autoencoder. It compresses spatial features to an 8-by-8 bottleneck, predicts a correction, and keeps a shortcut to preserve detail. I trained one model across three noise levels and retained the best validation checkpoint.

**0:55-1:20 · slides 8-9.** I tuned blur only on validation images. At noise 0.10, the test PSNRs were {float(n['mean_psnr_db']):.2f} for the noisy input, {float(b['mean_psnr_db']):.2f} for blur and {float(a['mean_psnr_db']):.2f} decibels for the network. The paired network-minus-blur difference was {gain:+.2f} decibels. Higher is better.

**1:20-1:45 · slides 10 and 12.** Here are the same held-out images side by side, including the smallest Gaussian gain. The offline demo reloads the weights and produces these comparisons without retraining. Look for both residual speckle and blurred detail.

**1:45-2:00 · slides 14 and 16.** The network wins on the Gaussian test, while blur wins on the separate salt-and-pepper test. These are tiny images with synthetic noise, so real-camera use needs more testing. Thank you.

## Optional extension to three minutes (only if the presentation slot permits)

**2:00-3:00 · slides 8-15.** Explain that PSNR is computed per image and averaged; SSIM uses RGB channels and data range one. Point out the smallest positive gain selected by paired PSNR, describe how the initial plain-bottleneck pilot lost detail, then show the separate salt-and-pepper failure and its limits.
""")
    (prep/"long_walkthrough.md").write_text(f"""# 15-minute walkthrough and speaking script

Keep the executed notebook open beside the slides. Cell numbers below are 1-based, including Markdown cells. Use the saved outputs during recording; a full 25-epoch retraining would take too long for the video. The ZIP demo is the live working-code segment.

## 0:00-1:00 · slides 1-2 · notebook cell 1

“I'm Denali Archer. My question is whether a small learned denoiser can do better than two simple choices: keep the noisy image or smooth it with Gaussian blur. The use case is restoring low-resolution photographs corrupted by synthetic noise. This is a measured technology demo, not a claim about camera pipelines.” Show the three methods on the question slide, then point to the title in cell 1.

## 1:00-2:30 · slides 3-4 · cells 2-5

“I used the public CIFAR-10 RGB images. Each is only 32 by 32 pixels, so the problem is manageable on a CPU but fine texture is hard to recover. The train, validation and final test counts are {config['train_count']:,}, {config['val_count']:,} and {config['test_count']:,}. A fixed seed defines their indices. Every method receives the *same* corrupted pixels and clean target. Training gets fresh Gaussian noise; validation and test get fixed noise at standard deviations 0.05, 0.10 and 0.20.” Show the printed config in cell 3 and split rule in cell 5. Clarify that earlier exploratory models used other official-test images; the final subset is disjoint.

## 2:30-4:00 · slide 5 · cells 6-7

“The encoder turns a 3 by 32 by 32 image into 24 full-resolution features, then 48 at 16 by 16 and 64 at 8 by 8. The decoder upsamples again and predicts a three-channel correction. Learned skip features pass detail across the bottleneck, and the input shortcut makes the network learn a correction instead of the whole image from scratch. The output is clipped to the valid pixel range.” Show the model printout and parameter count in cell 7. Mention that Lecture 13 and HW06 introduced denoising autoencoders, but this is a separate RGB architecture and experiment.

## 4:00-5:30 · slide 6 · cell 8

“I minimized mean squared RGB error with Adam. The smoke test checked that an optimization step really changes weights and that weights save and reload. The curve shows each training epoch and fixed-validation error. I selected the lowest-validation-error checkpoint, epoch {config['best_epoch']} of {config['epochs']}, before final testing. Training ran locally on CPU; the total measured run was {config['total_seconds']/60:.1f} minutes.” Point out the two lines in cell 8 and avoid claiming the last epoch was necessarily best.

## 5:30-7:00 · slide 7 · cells 9-10

“Gaussian blur is a strong baseline, so I did not pick a weak arbitrary setting. I tried widths 0.4, 0.7, 1.0 and 1.3 pixels, then chose the highest validation PSNR separately for each noise severity. Blur width is a smoothing-kernel parameter, distinct from the standard deviation of the injected noise. Blur is told which severity it is evaluating, while the single network is not given a severity label.” Show the selected widths in cell 10. Explain that final test images did not select widths or weights.

## 7:00-9:00 · slides 8-9 · cells 11-13

“For each held-out image I calculated MSE, PSNR and SSIM. Lower MSE and higher PSNR or SSIM are better. I average *per-image* PSNR, then compare model and blur on paired image IDs. At noise 0.10, mean PSNR is {float(n['mean_psnr_db']):.2f} dB for the noisy input, {float(b['mean_psnr_db']):.2f} for blur and {float(a['mean_psnr_db']):.2f} for the network. The paired network-minus-blur result is {gain:+.2f} dB. The interval in cell 12 resamples image IDs; it describes uncertainty in this subset, not every possible photograph.” Show the full table and then the performance curve. State plainly where blur wins if any row has a negative difference.

## 9:00-11:00 · slides 10-11 · cells 14-15

“These rows use exactly the same clean image and noisy input across methods. The first row is near the median model-minus-blur score at noise 0.10. The second has the smallest network gain, {smallest_gaussian_gain(.10):+.2f} dB; even that gain is positive. The sample IDs are printed on the figure. Notice that blur removes speckle but can soften edges. A good numerical score does not prove the original fine detail was recovered.” Zoom into one row if screen recording makes 32-pixel images hard to see.

## 11:00-12:30 · slide 12 · cells 18-19

Run `python experiment.py demo` in the extracted ZIP folder, or execute cell 19 in the notebook. “This loads the compact saved weights and one bundled held-out sample. It adds fixed noise, runs blur and the network, displays the four aligned images, and checks them against the saved experiment within numerical tolerance. The full CIFAR archive and retraining are not needed for this demo.” Show the success message and figure. If the command is slow to start during a recording, the already executed notebook output is the verified fallback.

## 12:30-14:00 · slides 13-15 · cells 16-17 and 20

“The first plain bottleneck lost detail; an input residual helped low noise but was still behind tuned blur at medium and high noise in exploratory scoring. I added learned skip features and evaluated the final design on a disjoint test subset. As a separate check, I applied 10 percent salt-and-pepper corruption without retraining or retuning; its results are on slide 15 and cell 17. That test is descriptive, not interchangeable with Gaussian noise. Limits include synthetic corruption, small images, one seed and one baseline grid. Real photos need their own evaluation.”

## 14:00-15:00 · slides 14 and 16 · cell 20

“My conclusion is the measured trade-off on these images, including any severity where simple blur wins. The notebook, HTML and ZIP give the figures, per-image scores, code and an offline demo so someone else can inspect the result. The last slide holds both public video links. Thank you.” End early enough to avoid running over 15 minutes, and be ready to answer the questions in `qa_practice.md`.
""")
    (prep/"qa_practice.md").write_text(f"""# One-minute Q&A practice

**Why a bottleneck?** The 8×8 latent aggregates spatial context. The residual shortcut keeps fine input detail; the decoder learns a correction.

**How is noise defined?** Independent zero-mean Gaussian values at SD 0.05, 0.10 or 0.20 on [0,1], then clipped. New noise each training batch; fixed noise for validation and test.

**Any leakage?** Training and validation are disjoint seeded subsets of the official training split. Earlier pilot models were scored on the first 2,000 selected official-test images and informed the architecture. The final test uses a disjoint 2,000-image subset, untouched until the final checkpoint and blur choices were frozen.

**Why blur?** It is a cheap, strong classical baseline. Width is tuned using validation PSNR, separately from noise SD.

**What do the metrics mean?** MSE lower is better; PSNR and SSIM higher are better. PSNR is computed per image before averaging.

**Did the network always win?** At SD 0.10 the network beat blur on {100*float(p(.1)['autoencoder_win_fraction']):.1f}% of held-out images; its mean paired difference was {float(p(.1)['mean_psnr_gain_vs_blur_db']):+.2f} dB. The selected weakest result is in the notebook.

**Can it denoise real photos?** The experiment does not establish that. Camera noise and resolution differ from synthetic CIFAR-10 corruption.

**How does this differ from HW06?** HW06 Problem 5 used dropout on grayscale MNIST and a Lab 6 autoencoder. This final project uses a new RGB CIFAR-10 model, fresh Gaussian noise at three levels, tuned blur and paired held-out metrics. No HW06 weights or results are reused.
""")
    (prep/"submission_checklist.md").write_text("""# Personal finish and upload checklist

1. Review the report, slides, notebook and measured claims; rehearse the offline demo and Q&A.
2. Record a public 2-minute short video and a public 15-minute walkthrough. Confirm both YouTube links open without signing in.
3. From the project root, run `MPLCONFIGDIR=.mplconfig .venv/bin/python build_submission.py --short-url ACTUAL_SHORT_URL --long-url ACTUAL_LONG_URL`. This updates the six Canvas files and ZIP without retraining.
4. Run `MPLCONFIGDIR=.mplconfig .venv/bin/python verify_package.py --short-url ACTUAL_SHORT_URL --long-url ACTUAL_LONG_URL` and check that the abstract remains one page after the longer links are inserted.
5. Upload all six files in `submission/` separately to Canvas. The ZIP is an additional upload, not a substitute for the notebook, HTML, abstract, report or slides.
6. Attend the live online presentation and be ready for a one-minute Q&A.

The written requirements state Wednesday 16 December 2026 at 6:00 p.m. EST; the Canvas screenshot says available until 19 December. Treat the earlier stated due time as the working deadline unless Canvas explicitly confirms otherwise. This checklist is private preparation material and is excluded from the ZIP.
""")


def make_readme(config, short_url, long_url):
    readme = f"""# Image Denoising: Denali Archer

For CSCI E-89 Deep Learning, I compared a small image denoising network with Gaussian blur and the unchanged noisy image on CIFAR-10. The notebook shows the results from my completed run. `experiment.py` contains the full training code.

## Offline demo from the ZIP (no CIFAR-10 required)

Create a Python 3.10 environment, install `requirements.txt`, and run `python experiment.py demo` in the extracted project folder. It loads the saved model and sample image, checks the results against `outputs/demo_expected.npz`, and writes `demo.png`. You do not need to edit any paths.

## Full experiment

Download the official CIFAR-10 Python archive from https://www.cs.toronto.edu/~kriz/cifar.html into `data/cifar-10-python.tar.gz` and extract it there. Verify MD5 `c58f30108f718f92721af3b95e74349a`.

Run: `python experiment.py run --train-count {config['train_count']} --val-count {config['val_count']} --test-count {config['test_count']} --test-offset {config['test_offset']} --epochs {config['epochs']} --batch-size {config['batch_size']} --threads {config['threads']}`.

To regenerate the separate salt-and-pepper experiment after training, run `python generalization.py`. Both models use the same held-out subset. The network weights and blur setting stay fixed.

The full dataset is too large for the ZIP, so I included a small sample, the saved model, scores, settings and figures. The pilot run settings and scores are in `outputs/exploratory/`. I used different test images for those pilots and the final evaluation. My tested software versions are in `outputs/config.json`.

With the full CIFAR-10 data in place, run `python verify_results.py` to check saved scores and confirm the pilot and final test images do not overlap. The result is in `outputs/verification.json`.

## Video links

- Short presentation: {short_url}
- Full walkthrough: {long_url}
"""
    if "[" in short_url or "[" in long_url:
        readme += ("\nThe package is a draft until both video links are replaced. "
                   "To update them without retraining, run `python build_submission.py "
                   "--short-url ACTUAL_SHORT_URL --long-url ACTUAL_LONG_URL` "
                   "from the project root.\n")
    return readme


def package(output, readme):
    archive=output/f"{STEM}.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in ("experiment.py","generalization.py","verify_results.py","requirements.txt"):
            z.write(ROOT/name,name)
        z.writestr("README.md", readme)
        for sub in ("samples","outputs"):
            for path in sorted((ROOT/sub).rglob("*")):
                if path.is_file(): z.write(path,path.relative_to(ROOT))
        for path in sorted(output.glob(f"{STEM}.*")):
            if path.suffix != ".zip": z.write(path,path.name)
        path=output/f"{STEM}_report.docx"; z.write(path,path.name)
    assert archive.stat().st_size < 20_000_000, archive.stat().st_size
    return archive


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--short-url",default="https://youtu.be/blfQabKkZI8")
    ap.add_argument("--long-url",default="https://youtu.be/-H6un_-C8fw")
    ap.add_argument("--output-dir",default="submission")
    args=ap.parse_args()
    output=Path(args.output_dir).resolve(); output.mkdir(parents=True,exist_ok=True)
    config,s,p=read_results()
    readme = make_readme(config, args.short_url, args.long_url)
    if output == (ROOT / "submission").resolve():
        (ROOT / "README.md").write_text(readme)
        # Keep private rehearsal notes, which may have been edited since the first build.
        if not (ROOT / "presentation").exists():
            make_prep(config,s,p)
    build_notebook(ROOT,output,args.short_url,args.long_url)
    make_docs(output,config,s,p,args.short_url,args.long_url)
    count=make_slides(output,config,s,p,args.short_url,args.long_url)
    archive=package(output, readme)
    print("Built",count,"slides; ZIP",archive,archive.stat().st_size,"bytes")
    if "[" in args.short_url or "[" in args.long_url:
        print("PENDING: replace both YouTube URL placeholders before submission.")


if __name__=="__main__": main()
