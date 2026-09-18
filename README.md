# Holographic Blood Cell Analysis

A digital holographic microscopy (DHM) research project: reconstructing red blood
cell shape from laser interferograms (no stain, no fluorescence — the cell's own
effect on light phase), then using that reconstruction for two studies — total
haemoglobin concentration and malaria infection — via classical image processing
and, in the original run at this, a small ML classification attempt.

**Read the report online:** **[zaverichintan.github.io/physics](https://zaverichintan.github.io/physics/)**
— the full interactive page (3D phase surfaces, segmented single cells, the malaria
and haemoglobin comparisons), no install needed. It's the same file `run.sh` builds
locally, served from [`docs/`](docs/) via GitHub Pages.

**Run it yourself:** [`holographic_atlas/`](holographic_atlas/) — the one component in
this repo that's maintained and runs today. It's a from-scratch, Python 3
rebuild of the reconstruction algorithm below (materially lower background noise,
see its README for the measured before/after) plus an interactive visualization
app. Everything else in this repo is the earlier, exploratory work that led there,
kept for reference rather than as running code.

## Run it

```bash
cd holographic_atlas
./run.sh
```

That's the whole project's "how to run" — see
[`holographic_atlas/README.md`](holographic_atlas/README.md) for what it does and
why. Root-level `requirements.txt` (below) covers the same dependencies if you'd
rather install into your own environment from the repo root:

```bash
pip install -r requirements.txt
cd holographic_atlas && python3 build_atlas.py
```

## What's actually in this repo

```
physics/
├── images/                 # THE DATASET — off-axis holograms (.bmp), the only
│                            # thing every other folder here operates on
│   ├── adv/                #   a multi-cell field of view + numbered samples
│   ├── Haemoglobin/         #   5 donor groups, 8.0-16.4 g/dL, sample + reference pairs
│   ├── malaria/            #   positive / negative, sample + reference pairs
│   └── 08-02-2017/         #   raw calibration/setup captures
│
├── holographic_atlas/       # ★ the maintained app — see its own README
│
├── docs/index.html          # the built page, committed so GitHub Pages can serve it;
│                            # regenerate with `holographic_atlas/run.sh --publish`
│
├── image_manipulation/      # exploratory Python 2 scripts, the original
│   ├── phase_map_api.py     #   FFT demodulation + phase unwrap + manual background
│   ├── main/                #   near-duplicate iterations of the same script
│   └── CV algorithms/       #   segmentation experiments tried along the way
│                            #   (watershed, otsu, contour detection, background
│                            #   subtraction, circularity) while arriving at the
│                            #   approach in phase_map_api.py
│
├── deployable/deployable.py # a cleaner pass at the same reconstruction, extended
│                            # with per-cell morphology (volume, thickness stats,
│                            # sphericity, surface area) via skimage.regionprops,
│                            # meant to export one feature row per cell to CSV
│
├── data_manipulation/       # classification attempts on those exported features
│   ├── data_manu.py         #   random forest, malaria pos/neg
│   ├── data_manu_with_ada.py#   same, AdaBoost + decision tree variants
│   ├── data_trial.py, tensor_try.py  # further ML trials (the latter unfinished)
│   └── neural.py            #   a from-scratch backprop toy example, not project-specific
│
└── old_image/               # early single-image reconstruction outputs
```

### Why only one part of this still runs

The `image_manipulation/`, `deployable/`, and `data_manipulation/` scripts are
Python 2 (`print` statements, `xrange`) and call APIs that no longer exist as
written (`sklearn.cross_validation`, for one — moved to `model_selection` years
ago). They're kept as-is because they're the honest record of how the working
approach was arrived at, not because they run. Porting them wasn't part of this
pass; `holographic_atlas/` is a full rewrite of the reconstruction they were all
converging on, not a patch to any one of them.

## The research question, briefly

An off-axis hologram is a photograph of interference fringes; wherever a red blood
cell sits, it delays the wavefront passing through it and the fringes bend. Undoing
that (FFT demodulation → phase unwrapping → background compensation) recovers a
quantitative phase map — effectively the cell's optical thickness — without
staining it. Two questions were asked of that map here:

- **Haemoglobin concentration** — does a cell's optical dry mass track the donor's
  clinical g/dL? (`images/Haemoglobin/`, five donor groups)
- **Malaria** — does *Plasmodium falciparum* infection leave a detectable optical
  signature on an infected cell? (`images/malaria/`, positive vs. negative)

[The interactive page](https://zaverichintan.github.io/physics/) answers both today, with the caveats it
states plainly (small n, uncalibrated wavelength/pixel-size, no clean monotonic Hb
trend at this sample size). The `data_manipulation/` scripts were an earlier
attempt at answering the malaria question with a trained classifier instead of a
direct comparison; they were never finished into something runnable.
