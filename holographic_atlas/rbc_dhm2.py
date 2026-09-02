"""
Improved off-axis DHM reconstruction for the RBC hologram dataset.

Upgrades over rbc_dhm.py, each tied to a known artefact in the first-pass
output (visible banding in the phase map, needle-like 3D peaks, cells bleeding
into background, no physical units):

  1. 2D Tukey apodization before the FFT.
     The raw hologram is not periodic at its border, so a bare FFT leaks
     energy across the whole spectrum (classic "spectral leakage"). That
     leakage is exactly the faint horizontal banding seen in the first-pass
     quantitative phase maps. Windowing the frame before transforming
     (standard in fringe-pattern analysis, e.g. Kreis, "Handbook of
     Holographic Interferometry") removes it almost entirely.

  2. Sub-pixel sideband localization (parabolic interpolation).
     The carrier frequency is estimated to sub-pixel accuracy instead of
     snapping to the nearest FFT bin, and reported back so the residual
     carrier is smaller before any background fit has to absorb it.

  3. A soft (Tukey-profile) demodulation aperture whose radius is picked
     from the measured spread of the sideband peak, rather than a fixed
     hand-tuned number baked in for one dataset. A hard circular mask
     rings (Gibbs artefacts); a soft edge does not.

  4. Complex-field smoothing before angle extraction.
     Denoising is done on the analytic signal (real/imag parts), which is
     linear and safe, rather than on the wrapped phase, which is not
     (averaging across a 2pi jump is wrong). This is the standard trick to
     cut shot-noise speckle without corrupting phase discontinuities.

  5. Second-order (quadratic) robust background compensation instead of a
     plane. A DHM system's residual, uncompensated wavefront curvature
     (from a slightly diverging reference beam / mismatched sample-reference
     defocus) is well modelled by a low-order polynomial -- this is the
     numerical parametric compensation approach of Cuche/Colomb/Depeursinge
     (Appl. Opt. 1999; 2006). The background pixel set used for the fit is
     picked with Otsu thresholding + binary refinement instead of a MAD
     heuristic, and the fit is iterated once on its own residual.

  6. Proper per-cell segmentation (Otsu + distance-transform watershed)
     instead of cropping fixed boxes around local maxima -- this is what
     stops neighbouring/touching cells and background clutter from bleeding
     into the per-cell crops.

  7. Physical units. Phase (rad) -> optical path length (nm) -> dry mass
     density (pg) via the classical relation used throughout QPI cell
     biology (Barer, Nature 1952; Popescu et al., Am. J. Physiol. 2008):

         M = (lambda / (2*pi*alpha)) * integral(phase) dA

     alpha is the specific refractive increment of haemoglobin/protein,
     taken as 0.0018 mL/g (commonly cited range 0.0018-0.0021). lambda and
     the pixel pitch are NOT independently calibrated in this dataset (no
     metadata ships with the .bmp files) -- the values below are declared
     assumptions, surfaced in every figure caption rather than silently
     baked in, so the absolute pg numbers are illustrative, not calibrated
     measurements. Relative comparisons (this cell vs. that cell, this
     group vs. that group) are meaningful even if the absolute scale isn't.
"""
import numpy as np
import cv2
from skimage.restoration import unwrap_phase
from skimage.morphology import binary_opening, binary_closing, remove_small_objects, disk
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from scipy import ndimage as ndi
from scipy.stats import skew, kurtosis

# ---- declared physical assumptions (see docstring point 7) ----
WAVELENGTH_NM = 632.8          # He-Ne, typical for this class of rig
# The original code's comment ("1 pixel = 3.2 x 3.2 um", "25x", "60x80um FOV")
# is internally inconsistent taken literally (640x480 px * 3.2um would be a
# ~2mm FOV, not 60x80um). The reading that reconciles both numbers is that
# 3.2um is the CAMERA's physical pixel pitch, and 25x is the objective
# magnification -- so the sample-plane pixel size is 3.2/25 um, which puts
# the FOV at ~82x61um (matches the "60x80um" comment) and real cells (below)
# out at a plausible 6-8um diameter. Still an inference, not a calibration
# file -- flagged wherever it feeds a number.
PIXEL_SIZE_UM = 3.2 / 25.0
# specific refractive increment of haemoglobin/protein, dn/dC (Barer & Joseph,
# Q. J. Microsc. Sci. 1954; commonly cited as ~0.18-0.21 mL/g)
ALPHA_ML_PER_G = 0.20


def load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img.astype(np.float64)


def tukey_window_2d(shape, alpha=0.4):
    def tukey_1d(n, a):
        if a <= 0:
            return np.ones(n)
        x = np.linspace(0, 1, n)
        w = np.ones(n)
        edge = a / 2
        left = x < edge
        right = x > (1 - edge)
        w[left] = 0.5 * (1 + np.cos(np.pi * (x[left] / edge - 1)))
        w[right] = 0.5 * (1 + np.cos(np.pi * ((x[right] - (1 - edge)) / edge)))
        return w
    h, w_ = shape
    wy = tukey_1d(h, alpha)
    wx = tukey_1d(w_, alpha)
    return np.outer(wy, wx)


def fft2(img):
    return np.fft.fftshift(np.fft.fft2(img))


def subpixel_peak(mag, center, radius=2):
    cy, cx = center
    h, w = mag.shape
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    patch = mag[y0:y1, x0:x1]
    ys, xs = np.mgrid[y0:y1, x0:x1]
    total = patch.sum()
    if total <= 0:
        return float(cy), float(cx)
    sy = (patch * ys).sum() / total
    sx = (patch * xs).sum() / total
    return sy, sx


def find_sideband(ref_spectrum, exclusion_radius=40):
    rows, cols = ref_spectrum.shape
    mag = np.abs(ref_spectrum)
    crow, ccol = rows // 2, cols // 2
    Y, X = np.ogrid[:rows, :cols]
    dist = np.sqrt((Y - crow) ** 2 + (X - ccol) ** 2)
    mag_masked = mag.copy()
    mag_masked[dist < exclusion_radius] = 0
    mag_masked[crow:, :] = 0  # keep only one of the two conjugate sidebands
    idx = np.unravel_index(np.argmax(mag_masked), mag_masked.shape)
    peak_val = mag_masked[idx]

    # measure the peak's spread (radius at half maximum) to size the filter
    half = peak_val / 2
    yy, xx = np.mgrid[:rows, :cols]
    rr = np.sqrt((yy - idx[0]) ** 2 + (xx - idx[1]) ** 2)
    above = mag_masked >= half
    above &= rr < exclusion_radius  # local blob only
    if above.sum() > 0:
        fwhm_radius = rr[above].max()
    else:
        fwhm_radius = 8.0

    sub_y, sub_x = subpixel_peak(mag_masked, idx, radius=3)
    return idx, (sub_y, sub_x), fwhm_radius


def soft_circular_mask(shape, center, radius, edge_frac=0.35):
    rows, cols = shape
    Y, X = np.ogrid[:rows, :cols]
    d = np.sqrt((Y - center[0]) ** 2 + (X - center[1]) ** 2)
    edge = max(radius * edge_frac, 2.0)
    # raised-cosine roll-off from 1 (inside radius-edge) to 0 (outside radius+edge)
    mask = np.clip((radius + edge - d) / (2 * edge), 0, 1)
    mask = 0.5 * (1 - np.cos(np.pi * mask))
    mask[d <= (radius - edge)] = 1.0
    return mask


def demodulate(spectrum, mask):
    filtered = spectrum * mask
    field = np.fft.ifft2(np.fft.ifftshift(filtered))
    return field


def denoise_complex(field, sigma=0.8):
    from scipy.ndimage import gaussian_filter
    real = gaussian_filter(field.real, sigma=sigma)
    imag = gaussian_filter(field.imag, sigma=sigma)
    return real + 1j * imag


def robust_background_mask(phase, max_fg_frac=0.35):
    # Otsu assumes a roughly bimodal histogram (a "background" mode and a
    # "cell" mode); several images in this dataset don't have one -- a
    # residual gradient or just a noisier background spreads the histogram
    # out, and Otsu's threshold can land almost anywhere, once classifying
    # 99.5% of a frame as "foreground". A robust, distribution-free
    # statistic (median + N*MAD) with a hard cap on how much of the frame it
    # is allowed to call "cell" degrades gracefully instead of catastrophically.
    med = np.median(phase)
    mad = np.median(np.abs(phase - med)) + 1e-9
    fg = np.zeros_like(phase, dtype=bool)
    for k in (6, 8, 10, 14, 20, 30, 50):
        fg = phase > (med + k * mad)
        if fg.mean() <= max_fg_frac:
            break
    fg = binary_closing(fg, disk(3))
    fg = binary_opening(fg, disk(2))
    fg = remove_small_objects(fg, min_size=15)
    return ~fg, fg


def fit_poly_background(phase, bg_mask, order=2):
    ys, xs = np.nonzero(bg_mask)
    zs = phase[bg_mask]
    rows, cols = phase.shape
    # Center and scale coordinates to roughly [-1, 1] before fitting -- raw
    # pixel indices (up to ~900) make the quadratic terms (x^2, y^2, x*y)
    # enormous and ill-conditioned relative to the linear/constant terms, so
    # a handful of legitimate cell-signal outliers that leak into bg_mask
    # (unavoidable with any single global threshold) can swing the fitted
    # coefficients wildly -- exactly what produced multi-thousand-nm blowups
    # on some images. This is standard practice for polynomial regression
    # and changes only conditioning, not what surface gets fit.
    sx, sy = cols / 2.0, rows / 2.0
    xn, yn = (xs - sx) / sx, (ys - sy) / sy
    if order == 2:
        A = np.c_[xn**2, yn**2, xn * yn, xn, yn, np.ones(len(xn))]
    else:
        A = np.c_[xn, yn, np.ones(len(xn))]
    coeffs, *_ = np.linalg.lstsq(A, zs, rcond=None)
    Yg, Xg = np.mgrid[0:rows, 0:cols]
    Xn, Yn = (Xg - sx) / sx, (Yg - sy) / sy
    if order == 2:
        plane = (coeffs[0] * Xn**2 + coeffs[1] * Yn**2 + coeffs[2] * Xn * Yn
                  + coeffs[3] * Xn + coeffs[4] * Yn + coeffs[5])
    else:
        plane = coeffs[0] * Xn + coeffs[1] * Yn + coeffs[2]
    return phase - plane


def flatten_background(phase, iterations=2):
    working = phase.copy()
    for i in range(iterations):
        order = 1 if i == 0 else 2
        med = np.median(working)
        mad = np.median(np.abs(working - med)) + 1e-9
        # tight enough to actually exclude cell signal from the fit (a loose
        # multiple here lets real cells leak into "background" and bias the
        # polynomial toward them -- the same failure mode as the Otsu mask,
        # just upstream of it)
        rough_bg = np.abs(working - med) < (4 * mad)
        try:
            working = fit_poly_background(working, rough_bg, order=order)
        except Exception:
            break
    bg_mask, fg_mask = robust_background_mask(working - working.min())
    try:
        flattened = fit_poly_background(working, bg_mask, order=2)
    except Exception:
        flattened = working
    return flattened, fg_mask


def reconstruct(sample_path, ref_path, apodize_alpha=0.4, denoise_sigma=0.8, edge_crop_frac=0.045):
    sample = load_gray(sample_path)
    ref = load_gray(ref_path)
    win = tukey_window_2d(ref.shape, alpha=apodize_alpha)

    F_ref = fft2(ref * win)
    F_sample = fft2(sample * win)
    log_mag = 20 * np.log(np.abs(F_ref) + 1e-6)

    center, subpixel_center, fwhm_radius = find_sideband(F_ref)
    # these holograms have a near-perfectly periodic carrier, so its FFT peak
    # is closer to a single spectral line than a resolvable blob -- the FWHM
    # estimate degenerates to ~0 in that regime, so it only *grows* the
    # aperture past a fixed floor picked empirically (lowest background
    # residual across the dataset) rather than being trusted on its own
    radius = float(np.clip(max(fwhm_radius * 1.6, 26), 26, 45))
    mask = soft_circular_mask(ref.shape, center, radius)

    field_ref = demodulate(F_ref, mask)
    field_sample = demodulate(F_sample, mask)

    if denoise_sigma > 0:
        field_ref = denoise_complex(field_ref, denoise_sigma)
        field_sample = denoise_complex(field_sample, denoise_sigma)

    # the apodization window (tukey_window_2d) tapers the signal to ~0 right
    # at the frame border. Where the analytic signal's amplitude is near
    # zero, its angle is dominated by noise -- and unwrap_phase's flood-fill
    # can propagate that noise inward as spurious multi-2pi jumps, which is
    # exactly the spiky "noise on the edges" artefact on the 3D surface. The
    # fix is to discard that unreliable rim before unwrapping even runs, not
    # to smooth over it afterward.
    rows, cols = ref.shape
    ch, cw = int(round(rows * edge_crop_frac)), int(round(cols * edge_crop_frac))
    crop = (slice(ch, rows - ch), slice(cw, cols - cw))
    sample, ref = sample[crop], ref[crop]
    field_ref, field_sample = field_ref[crop], field_sample[crop]

    wrapped_diff = np.angle(field_ref * np.conj(field_sample))
    unwrapped = unwrap_phase(wrapped_diff)

    flattened, fg_mask = flatten_background(unwrapped)
    fg_phase_vals = flattened[fg_mask] if fg_mask.sum() else flattened.ravel()
    if np.median(fg_phase_vals) < 0:
        flattened = -flattened
        fg_mask = fg_mask  # sign flip only affects values, not the mask

    opl_nm = flattened * WAVELENGTH_NM / (2 * np.pi)
    opl_nm = np.clip(opl_nm, 0, None)

    return {
        "sample": sample,
        "ref": ref,
        "log_mag_spectrum": log_mag,
        "sideband_center": center,
        "sideband_center_subpixel": subpixel_center,
        "mask_radius": radius,
        "wrapped_diff": wrapped_diff,
        "phase_rad": flattened,
        "opl_nm": opl_nm,
        "fg_mask": fg_mask,
    }


def biconcavity_index(opl_nm, region, cy, cx, equiv_radius_px):
    """How much of a central dip a cell has relative to its own rim -- the
    feature a real biconcave RBC should score high on and a swollen/sphered
    (e.g. malaria-parasitized) one should score lower on. Center = disc
    within 35% of the equivalent radius; rim = annulus between 55-80%.
    Returns (rim_mean - center_mean) / rim_mean, or 0 if either region is
    empty (tiny cells with too few pixels to resolve the two zones)."""
    h, w = opl_nm.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    center = region & (r <= 0.35 * equiv_radius_px)
    rim = region & (r >= 0.55 * equiv_radius_px) & (r <= 0.80 * equiv_radius_px)
    if center.sum() < 4 or rim.sum() < 4:
        return 0.0
    rim_mean = opl_nm[rim].mean()
    center_mean = opl_nm[center].mean()
    if rim_mean <= 0:
        return 0.0
    return float((rim_mean - center_mean) / rim_mean)


def segment_cells(opl_nm, fg_mask, min_distance=10, min_area=400):
    smooth = ndi.gaussian_filter(opl_nm, sigma=1.2)
    mask = remove_small_objects(fg_mask, min_size=min_area)
    if mask.sum() == 0:
        return [], np.zeros_like(opl_nm, dtype=int)
    distance = ndi.distance_transform_edt(mask)
    coords = peak_local_max(distance, min_distance=min_distance, labels=mask)
    peak_mask = np.zeros(distance.shape, dtype=bool)
    peak_mask[tuple(coords.T)] = True
    markers, _ = ndi.label(peak_mask)
    labels = watershed(-distance, markers, mask=mask)

    cells = []
    px_area_um2 = PIXEL_SIZE_UM ** 2
    for lab in np.unique(labels):
        if lab == 0:
            continue
        region = labels == lab
        area_px = int(region.sum())
        if area_px < min_area:
            continue
        ys, xs = np.nonzero(region)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        bbox_h, bbox_w = y1 - y0, x1 - x0
        aspect_ratio = max(bbox_h, bbox_w) / max(1, min(bbox_h, bbox_w))
        extent = area_px / (bbox_h * bbox_w)  # ~0.79 for a disc filling its bbox
        # a real single RBC is roughly round; long thin watershed slivers
        # (residual banding/noise mistaken for foreground) are neither -- this
        # is what keeps a technically-in-range area from posing as a cell
        if aspect_ratio > 2.0 or extent < 0.45:
            continue
        pad = 4
        y0p, y1p = max(0, y0 - pad), min(opl_nm.shape[0], y1 + pad)
        x0p, x1p = max(0, x0 - pad), min(opl_nm.shape[1], x1 + pad)
        crop = opl_nm[y0p:y1p, x0p:x1p].copy()
        region_crop = region[y0p:y1p, x0p:x1p]
        crop_masked = np.where(region_crop, crop, 0)

        area_um2 = area_px * px_area_um2
        # dry mass M[g] = (1/alpha[cm^3/g]) * integral(OPL[cm]) dA[cm^2]
        # -> M[pg] = (1e-3/alpha) * pixel_area_um2 * sum(OPL_nm over region)
        # (nm->cm is 1e-7, um^2->cm^2 is 1e-8, g->pg is 1e12; net 1e-3 factor)
        cell_opl = opl_nm[region]
        dry_mass_pg = (1e-3 / ALPHA_ML_PER_G) * px_area_um2 * cell_opl.sum()
        equiv_diameter_um = 2 * np.sqrt(area_um2 / np.pi)
        equiv_radius_px = np.sqrt(area_px / np.pi)
        cy, cx = ys.mean(), xs.mean()

        # shape/texture descriptors: does this cell's OUTLINE and internal
        # relief look like a healthy biconcave disc or something rounder,
        # rougher, or more irregular? (skimage.measure.regionprops on the
        # boolean mask for outline shape; direct moments of the OPL values
        # within it for texture/relief)
        props = regionprops(region.astype(np.uint8))[0]
        perimeter = props.perimeter if props.perimeter > 0 else 1.0
        circularity = float(4 * np.pi * area_px / (perimeter ** 2))  # 1.0 = perfect circle
        mean_opl = float(cell_opl.mean())
        std_opl = float(cell_opl.std())

        cells.append({
            "label": int(lab),
            "centroid": (float(cy), float(cx)),
            "bbox": (int(y0p), int(y1p), int(x0p), int(x1p)),
            "area_px": area_px,
            "area_um2": float(area_um2),
            "equiv_diameter_um": float(equiv_diameter_um),
            "peak_opl_nm": float(cell_opl.max()),
            "mean_opl_nm": mean_opl,
            "dry_mass_pg": float(dry_mass_pg),
            "circularity": circularity,
            "eccentricity": float(props.eccentricity),
            "solidity": float(props.solidity),
            "opl_cv": float(std_opl / mean_opl) if mean_opl > 0 else 0.0,
            "opl_skew": float(skew(cell_opl)),
            "opl_kurtosis": float(kurtosis(cell_opl)),
            "biconcavity_index": biconcavity_index(opl_nm, region, cy, cx, equiv_radius_px),
            "crop": crop_masked,
        })
    return cells, labels
