#!/usr/bin/env python3
"""
Holographic RBC Atlas -- build the interactive visualization app.

Runs the full reconstruction + segmentation pipeline over physics/images/,
then bakes the results into a single self-contained HTML file (Plotly.js,
no server needed) and opens it in your default browser.

Usage:
    python3 build_atlas.py            # process everything, build, open
    python3 build_atlas.py --no-open  # build only, don't launch a browser
    python3 build_atlas.py --skip-processing  # reuse data/*.json from a
                                       # previous run and just rebuild the HTML
    python3 build_atlas.py --publish  # also copy the page to ../docs/index.html,
                                       # which is what GitHub Pages serves
"""
import argparse
import json
import subprocess
import sys
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TEMPLATE = BASE_DIR / "artifact_template.html"
OUTPUT = BASE_DIR / "output" / "rbc_atlas.html"
# What GitHub Pages serves at https://zaverichintan.github.io/physics/ -- the only
# generated file in this repo that is committed, because the hosted page is it.
PAGES_COPY = BASE_DIR.parent / "docs" / "index.html"


def check_dependencies():
    missing = []
    for mod in ["numpy", "cv2", "matplotlib", "skimage", "scipy"]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        print(f"Missing dependencies: {', '.join(missing)}")
        print(f"Install them with:\n    pip install -r {BASE_DIR / 'requirements.txt'}")
        sys.exit(1)


def run_pipeline():
    print("Reconstructing holograms and segmenting cells (physics/images/)...")
    result = subprocess.run([sys.executable, str(BASE_DIR / "process_all.py")], cwd=BASE_DIR)
    if result.returncode != 0:
        print("Pipeline failed -- see errors above.")
        sys.exit(1)


def build_html():
    print("Building interactive page...")
    tpl = TEMPLATE.read_text()
    for name, placeholder in [("hero", "__HERO_JSON__"),
                               ("hb_series", "__HB_JSON__"),
                               ("malaria", "__MALARIA_JSON__")]:
        data_file = DATA_DIR / f"{name}.json"
        if not data_file.exists():
            print(f"Missing {data_file} -- run without --skip-processing first.")
            sys.exit(1)
        tpl = tpl.replace(placeholder, data_file.read_text())
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(tpl)
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size / 1e6:.1f} MB)")


def publish_to_docs():
    PAGES_COPY.parent.mkdir(exist_ok=True)
    PAGES_COPY.write_text(OUTPUT.read_text())
    # Tells GitHub Pages to serve the directory as-is rather than running Jekyll over it.
    (PAGES_COPY.parent / ".nojekyll").touch()
    print(f"Published {PAGES_COPY} -- commit and push it to update the hosted page")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-open", action="store_true", help="don't launch a browser")
    parser.add_argument("--skip-processing", action="store_true",
                         help="reuse existing data/*.json instead of re-running reconstruction")
    parser.add_argument("--publish", action="store_true",
                         help="also write ../docs/index.html, the copy GitHub Pages serves")
    args = parser.parse_args()

    check_dependencies()
    if not args.skip_processing:
        run_pipeline()
    build_html()
    if args.publish:
        publish_to_docs()

    if not args.no_open:
        webbrowser.open(f"file://{OUTPUT}")
        print("Opened in your default browser.")
    else:
        print(f"Open it yourself: file://{OUTPUT}")


if __name__ == "__main__":
    main()
