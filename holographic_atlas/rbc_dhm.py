"""
Off-axis digital holographic microscopy (DHM) reconstruction for the RBC
hologram dataset in physics/images/.

Pipeline (same physics as the original phase_map_api.py, modernized):
  1. Load sample hologram + empty-field reference hologram (raw interferograms
     with a tilted-plane-wave carrier -> parallel fringes bent wherever a
     cell changes the optical path length).
  2. FFT both, auto-locate the +1 diffraction order (sideband) in the
     reference spectrum (cleanest carrier peak) and keep it fixed for both
     images so the same demodulation is applied consistently.
  3. Band-pass/inverse-FFT to recover the complex analytic signal -> wrapped
     phase via np.angle (equivalent to the original cv2.cartToPolar route).
  4. Subtract sample phase from reference phase to cancel system aberration
     and the carrier tilt, unwrap with skimage.
  5. Flatten residual background tilt with a robust plane fit (replaces the
     original's manual mouse-drag background box) and convert radians of
     phase to nanometres of optical path length (OPL).
"""
import numpy as np
import cv2
from skimage.restoration import unwrap_phase

WAVELENGTH_NM = 632.8  # He-Ne laser, typical for this class of DHM rig


def load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img.astype(np.float64)


def fft2(img):
    return np.fft.fftshift(np.fft.fft2(img))


def find_sideband(ref_spectrum, exclusion_radius=40):
    rows, cols = ref_spectrum.shape
    mag = np.abs(ref_spectrum)
    crow, ccol = rows // 2, cols // 2
    Y, X = np.ogrid[:rows, :cols]
    dist = np.sqrt((Y - crow) ** 2 + (X - ccol) ** 2)
    mag_masked = mag.copy()
    mag_masked[dist < exclusion_radius] = 0
    # only search the upper half so we consistently pick the same one of the
    # two conjugate-symmetric sidebands run to run
    mag_masked[crow:, :] = 0
    idx = np.unravel_index(np.argmax(mag_masked), mag_masked.shape)
    return idx  # (row, col)


def circular_mask(shape, center, radius):
    rows, cols = shape
    Y, X = np.ogrid[:rows, :cols]
    d = np.sqrt((Y - center[0]) ** 2 + (X - center[1]) ** 2)
    mask = (d <= radius).astype(np.float64)
    # soft edge (Gaussian taper) to avoid ringing artefacts from a hard disc
    soft = np.exp(-np.clip(d - radius, 0, None) ** 2 / (2 * (radius * 0.15 + 1) ** 2))
    return np.where(d <= radius, 1.0, soft)


def demodulate(img, spectrum, mask):
    filtered = spectrum * mask
    field = np.fft.ifft2(np.fft.ifftshift(filtered))
    return field  # complex analytic signal


def fit_and_subtract_background_plane(phase, robust_frac=0.55):
    """Flatten residual tilt/curvature using pixels that look like background
    (close to the modal/median phase), fitting a plane by least squares."""
    med = np.median(phase)
    mad = np.median(np.abs(phase - med)) + 1e-9
    bg_mask = np.abs(phase - med) < (robust_frac * mad * 8)
    ys, xs = np.nonzero(bg_mask)
    zs = phase[bg_mask]
    A = np.c_[xs, ys, np.ones(len(xs))]
    coeffs, *_ = np.linalg.lstsq(A, zs, rcond=None)
    rows, cols = phase.shape
    Yg, Xg = np.mgrid[0:rows, 0:cols]
    plane = coeffs[0] * Xg + coeffs[1] * Yg + coeffs[2]
    return phase - plane, bg_mask


def reconstruct(sample_path, ref_path, mask_radius=30):
    sample = load_gray(sample_path)
    ref = load_gray(ref_path)

    F_ref = fft2(ref)
    F_sample = fft2(sample)
    log_mag = 20 * np.log(np.abs(F_ref) + 1e-6)

    center = find_sideband(F_ref)
    mask = circular_mask(ref.shape, center, mask_radius)

    field_ref = demodulate(ref, F_ref, mask)
    field_sample = demodulate(sample, F_sample, mask)

    phase_ref = np.angle(field_ref)
    phase_sample = np.angle(field_sample)

    wrapped_diff = np.angle(np.exp(1j * (phase_ref - phase_sample)))
    unwrapped = unwrap_phase(wrapped_diff)

    flattened, bg_mask = fit_and_subtract_background_plane(unwrapped)
    # sign convention: cells (higher refractive index than plasma) should read
    # as a positive phase bump above the background
    if np.median(flattened[~bg_mask]) < 0:
        flattened = -flattened

    opl_nm = flattened * WAVELENGTH_NM / (2 * np.pi)

    return {
        "sample": sample,
        "ref": ref,
        "log_mag_spectrum": log_mag,
        "sideband_center": center,
        "mask_radius": mask_radius,
        "wrapped_diff": wrapped_diff,
        "phase_rad": flattened,
        "opl_nm": opl_nm,
        "bg_mask": bg_mask,
    }
