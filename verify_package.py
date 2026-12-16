"""Inspect six Canvas files and prove the ZIP's offline demo runs after extraction."""
import argparse
import hashlib
import html as html_module
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import nbformat
from docx import Document
from pptx import Presentation

STEM = "ImageDenoising_ArcherDenali"
EXPECTED = {f"{STEM}{ext}" for ext in (".ipynb", ".html", ".docx", "_report.docx", ".pptx", ".zip")}


def digest(data): return hashlib.sha256(data).hexdigest()


def document_text(path): return [p.text for p in Document(path).paragraphs if p.text.strip()]


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--dir",default="submission")
    ap.add_argument("--short-url", default="https://youtu.be/blfQabKkZI8")
    ap.add_argument("--long-url", default="https://youtu.be/-H6un_-C8fw")
    args=ap.parse_args(); folder=Path(args.dir).resolve()
    actual={p.name for p in folder.iterdir() if p.is_file()}
    assert actual == EXPECTED, ("six separate files",actual ^ EXPECTED)
    zip_path=folder/f"{STEM}.zip"
    assert zip_path.stat().st_size < 20_000_000
    nb=nbformat.read(folder/f"{STEM}.ipynb",as_version=4)
    assert any(cell.get("execution_count") for cell in nb.cells if cell.cell_type=="code")
    assert not any(out.get("output_type")=="error" for cell in nb.cells for out in cell.get("outputs",[]))
    html=(folder/f"{STEM}.html").read_text()
    assert html.count("data:image/png;base64") >= 3 and "Traceback (most recent call last)" not in html
    demo = next(c for c in nb.cells if c.cell_type == "code" and "Offline demo matches saved run." in c.source)
    png = next((o.get("data", {}).get("image/png") for o in demo.outputs if o.get("data", {}).get("image/png")), None)
    assert png and "".join(png.split()) in "".join(html.split()), "Offline demo image missing from notebook or HTML"
    assert "FigureCanvasAgg is non-interactive" not in html
    abstract=document_text(folder/f"{STEM}.docx")
    report=document_text(folder/f"{STEM}_report.docx")
    assert report[:len(abstract)]==abstract
    slides=Presentation(folder/f"{STEM}.pptx")
    assert 10<=len(slides.slides)<=20
    assert all(sl.background.fill.fore_color.rgb == (255,255,255) for sl in list(slides.slides)[1:])
    slide_text="\n".join(shape.text for slide in slides.slides for shape in slide.shapes if shape.has_text_frame)
    assert "Archer, Denali" in slide_text and "Your Topic Name" not in slide_text and "@Your Name" not in slide_text
    placeholders = ("[SHORT_YOUTUBE_URL]", "[LONG_YOUTUBE_URL]")
    draft = (args.short_url, args.long_url) == placeholders
    assert args.short_url != args.long_url, "Use two different videos"
    if not draft:
        from urllib.parse import urlparse
        for url in (args.short_url, args.long_url):
            parsed = urlparse(url)
            assert parsed.scheme == "https" and parsed.hostname in {
                "youtu.be", "www.youtube.com", "youtube.com", "m.youtube.com"
            } and parsed.path.strip("/"), "Provide the YouTube watch or share URL"
    for token in (args.short_url,args.long_url):
        assert token in slide_text and token in "\n".join(abstract) and token in "\n".join(report) and token in html_module.unescape(html)
    with zipfile.ZipFile(zip_path) as z:
        if not draft:
            checks = [slide_text, *abstract, *report, html, z.read("README.md").decode(),
                      z.read(f"{STEM}.ipynb").decode()]
            assert not any(p in t for p in placeholders for t in checks), "Video placeholders remain"
            assert not any(t in checks[-2] for t in ("ACTUAL_SHORT_URL", "ACTUAL_LONG_URL", "not ready for submission"))
        bad=[n for n in z.namelist() if n.startswith(("data/",".venv/","sources/","presentation/","pilot/","pilot_residual/"))]
        assert not bad,bad
        for filename in EXPECTED-{f"{STEM}.zip"}:
            assert digest(z.read(filename))==digest((folder/filename).read_bytes()),filename
        assert all(x in z.namelist() for x in ("experiment.py","samples/clean_sample.npy","outputs/best_weights.pt","outputs/demo_expected.npz","README.md"))
        with tempfile.TemporaryDirectory(prefix="denoise_zip_check_") as tmp:
            z.extractall(tmp)
            run=subprocess.run([sys.executable,"experiment.py","demo"],cwd=tmp,text=True,capture_output=True,timeout=180)
            assert run.returncode==0,(run.stdout,run.stderr)
            assert "Offline demo verified" in run.stdout and (Path(tmp)/"demo.png").exists()
            print(run.stdout.strip())
    result={"six_files":True,"archive_bytes":zip_path.stat().st_size,"slides":len(slides.slides),
            "notebook_executed":True,"html_images_embedded":True,"report_first_page_text_matches_abstract":True,
            "archive_copies_match":True,"offline_demo_from_extracted_zip":True}
    result["video_status"] = "draft, links missing" if draft else "URLs inserted, check playback while signed out"
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
