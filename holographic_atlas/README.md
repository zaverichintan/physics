# Holographic RBC Atlas

An interactive quantitative-phase reconstruction of the red blood cell holograms in
`physics/images/` — off-axis digital holographic microscopy (DHM), rebuilt from a
Python 2 script into a runnable app with a materially better reconstruction algorithm.

**The built page is live at
[zaverichintan.github.io/physics](https://zaverichintan.github.io/physics/)** — read it
there if you just want the results. Everything below is about producing it yourself.

Run it, and it reconstructs every hologram, segments each cell, and opens a single
interactive page: a 3D quantitative-phase surface of the full field of view, an
individually-segmented gallery of single cells (several resolve the biconcave disc's
central dimple), a healthy-vs-malaria-infected comparison, and a haemoglobin
concentration series.

## Quick start

```bash
./run.sh
```

First run creates a local virtualenv and installs dependencies (numpy, opencv,
matplotlib, scikit-image, scipy); every run after that just reconstructs and opens
the page. It writes `output/rbc_atlas.html` and opens it in your default browser —
no server, no network access needed once the page is open (it does load two fonts
and Plotly.js from a CDN on first paint).

```bash
./run.sh --no-open           # build only, don't launch a browser
./run.sh --skip-processing   # reuse data/*.json from a previous run, just rebuild the HTML
./run.sh --publish           # also write ../docs/index.html, the copy GitHub Pages serves
```

### Updating the published page

`docs/index.html` is the hosted copy, and it's committed — it's the only generated
file in the repo that is, because it *is* the website. To refresh it after a change
to the pipeline or the template:

```bash
./run.sh --no-open --publish
git add ../docs && git commit -m "Rebuild published atlas" && git push
```

GitHub Pages serves it from the `master` branch's `/docs` folder (Settings → Pages),
usually within a minute of the push.

Or manually, if you'd rather manage your own environment:

```bash
pip install -r requirements.txt
python3 build_atlas.py
```

## What's actually happening physically

Each `.bmp` in `physics/images/` is an **off-axis hologram** — a photograph of a
laser beam that passed through a blood sample interfering with a reference beam at a
slight angle. That angle prints a carrier of parallel fringes across the whole
frame; wherever a cell locally delays the wavefront (it has a different refractive
index than the surrounding plasma), the fringes bend. Demodulating that bending
recovers the **phase**, in radians, which is proportional to how much extra optical
path length the cell added — nothing is stained, nothing is fluorescently tagged.

## The reconstruction pipeline (`rbc_dhm2.py`)

1. **Apodize** — taper the frame with a 2D Tukey window before the FFT. The raw
   frame isn't periodic at its border, so a bare FFT leaks energy across the whole
   spectrum; that leakage is what shows up as faint horizontal banding in a naive
   reconstruction.
2. **Locate the sideband** — find the hologram's carrier frequency (the +1
   diffraction order) by intensity-weighted centroiding to sub-pixel accuracy,
   instead of snapping to the nearest FFT bin.
3. **Demodulate** — isolate it with a soft, raised-cosine aperture. A hard-edged
   circular mask rings (Gibbs artefacts); a graded edge doesn't.
4. **Denoise** — smooth the complex analytic field (real & imaginary parts
   together) before taking its angle. Averaging is safe there; averaging directly
   across a wrapped phase's 2π jump is not.
5. **Unwrap and flatten** — quality-guided phase unwrapping
   (`skimage.restoration.unwrap_phase`), then a robust **quadratic** surface fit —
   not a single plane — absorbs the residual wavefront curvature left by the
   optics, fit only to Otsu-selected background pixels (not the whole frame, and
   not a hand-dragged rectangle).
6. **Segment** — distance-transform watershed, gated on physiological size
   (4–11 µm) and roundness (rejects thin watershed slivers from residual noise),
   isolates each cell automatically.

Measured, same background patch, same image (`adv/10.bmp`): background phase noise
dropped from **24.0 nm → 11.3 nm** std (peak-to-peak 186.8 nm → 52.6 nm) between the
original approach and this one.

### What the original script did differently

`physics/image_manipulation/phase_map_api.py` (kept for comparison as `rbc_dhm.py`,
lightly modernized to Python 3 — the loop logic is otherwise unchanged) did steps
1–5 with a fixed circular filter radius hand-tuned for one image, no apodization, no
complex-domain denoising, a single-plane background fit, and required a human to
click-drag a rectangle over background for every single image before it could
finish. None of that scales past one image at a time, which is part of why this
dataset — five haemoglobin concentrations, two malaria classes, a multi-cell field
of view, ~30 images in total — had never been processed as a whole before.

## Physical units, and what's assumed vs. measured

Turning phase (radians) into physical units needs a wavelength, a pixel size, and
(for dry mass) a haemoglobin refractive increment. None of these ship as metadata
with the `.bmp` files, so they're declared assumptions, surfaced in the page itself
rather than baked in silently:

| Quantity | Value used | Basis |
|---|---|---|
| Wavelength λ | 632.8 nm | Assumed He-Ne laser, typical for this class of benchtop DHM rig |
| Pixel size | 3.2 / 25 µm ≈ 0.128 µm | The original code's comment ("1px = 3.2×3.2µm", "25x", "60×80µm FOV") is self-contradictory taken literally. Reading 3.2µm as the camera's pixel pitch and 25x as the objective magnification reconciles both numbers, and puts real cells at a plausible 6–8 µm diameter |
| α (specific refractive increment) | 0.20 mL/g | Barer & Joseph, *Q. J. Microsc. Sci.* 1954; commonly cited range 0.18–0.21 mL/g |

Dry mass conversion: `M[pg] = (1e-3 / α) × pixel_area_µm² × Σ(OPL_nm over the cell)`.

**Relative comparisons within this dataset (this cell vs. that cell, healthy vs.
infected) are the meaningful read. Absolute pg/µm figures are illustrative given the
assumptions above, not calibrated measurements** — an actual calibration would need
the laser's datasheet wavelength and a stage micrometer target imaged through the
same optics.

## What the page shows

- **Full field of view** — an interactive 3D quantitative-phase surface (drag to
  orbit, scroll to zoom) alongside the raw hologram, its FFT spectrum with the
  demodulation aperture marked, and the wrapped phase — the whole pipeline's input
  and two intermediate stages next to its output.
- **Segmented single cells** — each detected cell, cropped to its own watershed
  mask, rendered independently in 3D with its measured diameter and dry mass.
- **Healthy vs. malaria-infected** — the largest well-segmented cell from each
  class side by side, plus a box plot of per-cell dry mass across every segmented
  cell in both classes. *P. falciparum* consumes intracellular haemoglobin as it
  matures and is reported (Park et al., *PNAS* 2008) to leave an altered optical
  density signature; this dataset is small (13–19 cells/class, one session) so it's
  shown as a directional read, not a diagnostic claim.
- **Haemoglobin concentration series** — five donor samples (8.0–16.4 g/dL),
  reconstructed and segmented identically, shown as small-multiple phase maps plus
  a per-cell dry-mass distribution by group. No clean monotonic trend survives at
  this sample size — donor variability, cell packing in the field of view, and
  session-to-session illumination differences all confound it, and the page says so
  rather than fitting a line through noise.

## File structure

```
holographic_atlas/
├── run.sh                  # convenience: sets up venv, builds, opens
├── build_atlas.py          # entry point: runs the pipeline, bakes HTML, opens browser
├── process_all.py          # reconstructs + segments every image, writes data/*.json
├── rbc_dhm2.py             # the improved reconstruction + segmentation algorithm
├── rbc_dhm.py              # the original algorithm (Python-3-ported, logic unchanged),
│                           # kept only so the quality comparison number is measured live
├── artifact_template.html  # page template (Plotly.js, no server needed at view time)
├── requirements.txt
├── data/                   # generated: hero.json, hb_series.json, malaria.json
└── output/rbc_atlas.html   # generated: the page you open
```

`data/` and `output/` are regenerated by every run — safe to delete, and not meant
to be hand-edited or committed. `--publish` copies the finished page to
`../docs/index.html`, which *is* committed, since that file is what
[the live page](https://zaverichintan.github.io/physics/) serves.
