import os, glob, json
from pathlib import Path
import numpy as np
from scipy.ndimage import zoom, gaussian_filter
from rbc_dhm2 import reconstruct, segment_cells, PIXEL_SIZE_UM, WAVELENGTH_NM, ALPHA_ML_PER_G
from rbc_dhm import reconstruct as reconstruct_v1
from shape_analysis import full_report

BASE_DIR = Path(__file__).resolve().parent
PHYS = str(BASE_DIR.parent / "images")   # holographic_atlas/ -> physics/images
OUT = str(BASE_DIR / "data")
os.makedirs(OUT, exist_ok=True)


def downsample(arr, target=(120, 160), anti_alias=True):
    zy, zx = target[0] / arr.shape[0], target[1] / arr.shape[1]
    if anti_alias:
        # low-pass before decimating -- naive downsampling of per-pixel phase
        # noise aliases into a jagged, spiky look once it hits a coarse grid
        # and gets rendered as a 3D surface (the "noise on the sides" issue:
        # the field of view's edges have the weakest fringe contrast and the
        # highest per-pixel noise, which a bare zoom() just carries through)
        sigma = max(0.4 / min(zy, zx), 0.6)
        arr = gaussian_filter(arr, sigma=sigma)
    small = zoom(arr, (zy, zx), order=1)
    return np.round(small, 1).tolist()


def flatten_display_background(opl_nm, fg_mask, bg_sigma=10, fg_sigma=1.2):
    """For full-field displays only (not per-cell crops, not measurements):
    smooth background pixels much harder than cell pixels. The background is
    genuinely noisier at the field of view's edges (weaker fringe contrast
    there), and a viewer reads that noise as texture on the cells' data --
    this keeps the cells crisp while quieting the empty plasma around them."""
    bg_smooth = gaussian_filter(opl_nm, sigma=bg_sigma)
    fg_smooth = gaussian_filter(opl_nm, sigma=fg_sigma)
    # feather the mask itself so the transition isn't a hard seam
    weight = gaussian_filter(fg_mask.astype(np.float64), sigma=3)
    return weight * fg_smooth + (1 - weight) * bg_smooth


def crop_to_list(crop, max_side=64):
    h, w = crop.shape
    if max(h, w) > max_side:
        z = max_side / max(h, w)
        crop = zoom(crop, z, order=1)
    return np.round(crop, 1).tolist()


# normal human RBC diameter is ~6-8.5um; a wider physiological gate (4-11um)
# rejects watershed debris/merged blobs without being so tight it only keeps
# the algorithm's best-case output
MIN_DIAM_UM, MAX_DIAM_UM = 4.0, 11.0


def process_pair(sample_path, ref_path, label, extra=None, with_crops=False):
    res = reconstruct(sample_path, ref_path)
    cells, labels = segment_cells(res["opl_nm"], res["fg_mask"])
    out_cells = []
    for c in cells:
        d = c["equiv_diameter_um"]
        if not (MIN_DIAM_UM <= d <= MAX_DIAM_UM):
            continue
        entry = {
            "label": label,
            "diam_um": round(d, 2),
            "dry_mass_pg": round(c["dry_mass_pg"], 2),
            "peak_opl_nm": round(c["peak_opl_nm"], 1),
            "mean_opl_nm": round(c["mean_opl_nm"], 1),
            "area_px": c["area_px"],
            "circularity": round(c["circularity"], 3),
            "eccentricity": round(c["eccentricity"], 3),
            "solidity": round(c["solidity"], 3),
            "opl_cv": round(c["opl_cv"], 3),
            "opl_skew": round(c["opl_skew"], 3),
            "opl_kurtosis": round(c["opl_kurtosis"], 3),
            "biconcavity_index": round(c["biconcavity_index"], 3),
            **(extra or {}),
        }
        if with_crops:
            entry["crop"] = crop_to_list(c["crop"])
        out_cells.append(entry)
    return res, out_cells


# ---------------- 1. Hero field of view ----------------
res_hero, hero_cells = process_pair(f"{PHYS}/adv/10.bmp", f"{PHYS}/r2.bmp", "hero", with_crops=True)
hero_display = flatten_display_background(res_hero["opl_nm"], res_hero["fg_mask"])
hero_fov = downsample(hero_display, target=(160, 213))
hologram_ds = downsample(res_hero["sample"], target=(140, 187))
spectrum_ds = downsample(np.clip(res_hero["log_mag_spectrum"], 0, None), target=(140, 187))
wrapped_ds = downsample(res_hero["wrapped_diff"], target=(140, 187))

def corner_patch(opl, row_frac=(0.05, 0.16), col_frac=(0.86, 0.98)):
    # shape-relative, not a hardcoded pixel box -- v2 now returns a cropped
    # frame (edge_crop_frac in rbc_dhm2.reconstruct), so a fixed absolute
    # slice sized for v1's full 640x480 would run out of bounds on it
    h, w = opl.shape
    r0, r1 = int(h * row_frac[0]), int(h * row_frac[1])
    c0, c1 = int(w * col_frac[0]), int(w * col_frac[1])
    return opl[r0:r1, c0:c1]


# concrete, measured before/after quality number for the write-up: same
# (relative) background patch location, away from any cell, v1 naive vs v2
# improved pipeline
res_v1 = reconstruct_v1(f"{PHYS}/adv/10.bmp", f"{PHYS}/r2.bmp")
corner_v1 = corner_patch(res_v1["opl_nm"])
corner_v2 = corner_patch(res_hero["opl_nm"])
quality = {
    "v1_bg_std_nm": round(float(corner_v1.std()), 1),
    "v2_bg_std_nm": round(float(corner_v2.std()), 1),
    "v1_bg_ptp_nm": round(float(corner_v1.max() - corner_v1.min()), 1),
    "v2_bg_ptp_nm": round(float(corner_v2.max() - corner_v2.min()), 1),
}
print("quality comparison:", quality)

with open(f"{OUT}/hero.json", "w") as f:
    json.dump({
        "fov": hero_fov,
        "fov_shape": [160, 213],
        "hologram": hologram_ds,
        "hologram_shape": [140, 187],
        "spectrum": spectrum_ds,
        "spectrum_shape": [140, 187],
        "wrapped": wrapped_ds,
        "wrapped_shape": [140, 187],
        "cells": hero_cells,
        "vmax": float(np.percentile(res_hero["opl_nm"], 99.7)),
        "quality": quality,
    }, f)
print("hero cells:", len(hero_cells))

# ---------------- 2. Haemoglobin concentration series ----------------
hb_groups = [("8Hb", 8.0), ("10.0Hb", 10.0), ("12Hb", 12.0), ("14.1Hb", 14.1), ("16.4Hb", 16.4)]
hb_all_cells = []
hb_representative = {}
for folder, gdl in hb_groups:
    a_files = sorted(glob.glob(f"{PHYS}/Haemoglobin/{folder}/a*.bmp"))
    group_cells = []
    rep_res = None
    for a in a_files:
        idx = os.path.basename(a).replace("a", "").replace(".bmp", "")
        r = f"{PHYS}/Haemoglobin/{folder}/r{idx}.bmp"
        if not os.path.exists(r):
            continue
        try:
            res, cells = process_pair(a, r, f"{gdl:g} g/dL", extra={"group_gdl": gdl})
            group_cells.extend(cells)
            if rep_res is None:
                rep_res = res
        except Exception as e:
            print("skip", a, e)
    hb_all_cells.extend(group_cells)
    if rep_res is not None:
        dm = [c["dry_mass_pg"] for c in group_cells]
        hb_representative[folder] = {
            "gdl": gdl,
            "fov": downsample(flatten_display_background(rep_res["opl_nm"], rep_res["fg_mask"]), target=(96, 128)),
            "fov_shape": [96, 128],
            "vmax": float(np.percentile(rep_res["opl_nm"], 99.7)),
            "n_cells": len(group_cells),
            "mean_dry_mass_pg": round(float(np.mean(dm)), 1) if dm else None,
            "median_dry_mass_pg": round(float(np.median(dm)), 1) if dm else None,
        }
    print(folder, "-> cells:", len(group_cells))

with open(f"{OUT}/hb_series.json", "w") as f:
    json.dump({"cells": hb_all_cells, "representative": hb_representative}, f)

# ---------------- 3. Malaria positive vs negative ----------------
malaria_all_cells = []
malaria_representative = {}
malaria_best_cells = {"positive": None, "negative": None}
for cls in ["positive", "negative"]:
    files = sorted(glob.glob(f"{PHYS}/malaria/{cls}/[0-9]*.bmp"))
    ref = f"{PHYS}/malaria/{cls}/r1.bmp"
    group_cells = []
    rep_res = None
    for a in files:
        try:
            res, cells = process_pair(a, ref, cls, extra={"slide_id": os.path.basename(a)}, with_crops=True)
            group_cells.extend(cells)
            if rep_res is None:
                rep_res = res
                rep_cells_for_pick = cells
        except Exception as e:
            print("skip", a, e)
    malaria_all_cells.extend(group_cells)
    if rep_res is not None:
        malaria_representative[cls] = {
            "fov": downsample(flatten_display_background(rep_res["opl_nm"], rep_res["fg_mask"]), target=(140, 140)),
            "fov_shape": [140, 140],
            "vmax": float(np.percentile(rep_res["opl_nm"], 99.7)),
        }
        if rep_cells_for_pick:
            best = max(rep_cells_for_pick, key=lambda c: c["area_px"])
            malaria_best_cells[cls] = dict(best)  # copy: bulk list below gets its crop popped
    print(cls, "-> cells:", len(group_cells))

# strip crops from the bulk malaria list (kept only in best_cells) to save space
for c in malaria_all_cells:
    c.pop("crop", None)

malaria_summary = {}
for cls in ["positive", "negative"]:
    dm = [c["dry_mass_pg"] for c in malaria_all_cells if c["label"] == cls]
    d = [c["diam_um"] for c in malaria_all_cells if c["label"] == cls]
    malaria_summary[cls] = {
        "n": len(dm),
        "mean_dry_mass_pg": round(float(np.mean(dm)), 1) if dm else None,
        "median_dry_mass_pg": round(float(np.median(dm)), 1) if dm else None,
        "mean_diam_um": round(float(np.mean(d)), 2) if d else None,
    }

print("running shape analysis (univariate stats + cross-validated classifiers)...")
shape_report = full_report(malaria_all_cells)

with open(f"{OUT}/malaria.json", "w") as f:
    json.dump({
        "cells": malaria_all_cells,
        "representative": malaria_representative,
        "best_cells": malaria_best_cells,
        "summary": malaria_summary,
        "shape_analysis": shape_report,
    }, f)

print("ALL DONE")
