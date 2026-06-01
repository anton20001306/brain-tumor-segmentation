"""
src/preprocess.py — MRI Preprocessing Pipeline
================================================
Brain Tumor Segmentation | EE7204 / EC7205 | University of Ruhuna

Pipeline stages (each can be toggled via config.yaml):
    1. N4ITK bias field correction   (SimpleITK)
    2. Z-score intensity normalisation
    3. Gaussian denoising            (skimage)
    4. CLAHE contrast enhancement    (OpenCV)

Usage
-----
    # Apply full pipeline to one numpy slice
    from src.preprocess import Preprocessor
    from src.utils import load_config

    cfg = load_config("config.yaml")
    prep = Preprocessor(cfg)
    processed_image = prep(raw_image)   # raw_image: float32 numpy (H, W)

    # Batch-process and save all slices to data/processed/
    python -m src.preprocess
"""

import os
import numpy as np
import cv2
import SimpleITK as sitk
from skimage.filters import gaussian
from skimage.exposure import equalize_adapthist
from pathlib import Path
from tqdm import tqdm

# Project imports
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_config
from src.dataset_loader import collect_files, load_mat_file


# ═══════════════════════════════════════════════════════════════
# Individual preprocessing steps
# ═══════════════════════════════════════════════════════════════

def bias_field_correction(image: np.ndarray) -> np.ndarray:
    """
    N4ITK bias field correction using SimpleITK.

    Removes slow-varying intensity inhomogeneity caused by MRI
    scanner imperfections (e.g. B1 field non-uniformity).

    Parameters
    ----------
    image : np.ndarray  float32, shape (H, W), range [0, 1]

    Returns
    -------
    np.ndarray  float32, shape (H, W), range [0, 1]
    """
    # SimpleITK expects uint16 for N4ITK
    image_uint16 = (image * 65535).astype(np.uint16)
    sitk_image   = sitk.GetImageFromArray(image_uint16)
    sitk_image   = sitk.Cast(sitk_image, sitk.sitkFloat32)

    # Create a binary mask (non-zero pixels) to focus correction
    mask_image = sitk.OtsuThreshold(sitk_image, 0, 1, 200)

    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50, 50, 50, 50])   # 4 resolution levels
    corrected = corrector.Execute(sitk_image, mask_image)

    result = sitk.GetArrayFromImage(corrected).astype(np.float32)

    # Re-normalise back to [0, 1]
    if result.max() > 0:
        result = result / result.max()

    return result


def zscore_normalise(image: np.ndarray) -> np.ndarray:
    """
    Z-score normalisation: (x - mean) / std, computed over
    non-zero (brain) pixels only to avoid background bias.

    Result is clipped to [-3, 3] and rescaled to [0, 1].

    Parameters
    ----------
    image : np.ndarray  float32, shape (H, W)

    Returns
    -------
    np.ndarray  float32, shape (H, W), range [0, 1]
    """
    brain_pixels = image[image > 0]

    if brain_pixels.size == 0:
        return image.copy()   # blank slice — return as-is

    mean = brain_pixels.mean()
    std  = brain_pixels.std()

    if std < 1e-8:
        return image.copy()

    normalised = (image - mean) / std

    # Clip outliers and rescale to [0, 1]
    normalised = np.clip(normalised, -3.0, 3.0)
    normalised = (normalised + 3.0) / 6.0

    return normalised.astype(np.float32)


def denoise(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """
    Gaussian denoising to suppress MRI acquisition noise.

    Uses skimage.filters.gaussian which handles float images
    natively. sigma=1.0 is gentle — enough to reduce noise
    without blurring tumour boundaries.

    Parameters
    ----------
    image : np.ndarray  float32, shape (H, W), range [0, 1]
    sigma : float       Gaussian kernel sigma (default 1.0)

    Returns
    -------
    np.ndarray  float32, shape (H, W), range [0, 1]
    """
    denoised = gaussian(image, sigma=sigma, preserve_range=True)
    return denoised.astype(np.float32)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: tuple  = (8, 8),
) -> np.ndarray:
    """
    CLAHE — Contrast Limited Adaptive Histogram Equalisation.

    Locally enhances contrast to make tumour boundaries more
    visible, while the clip_limit prevents over-amplifying noise.

    Parameters
    ----------
    image     : np.ndarray  float32, shape (H, W), range [0, 1]
    clip_limit: float       contrast limit (higher = more enhancement)
    tile_grid : tuple       (rows, cols) of contextual regions

    Returns
    -------
    np.ndarray  float32, shape (H, W), range [0, 1]
    """
    # skimage equalize_adapthist works directly on float [0, 1]
    # clip_limit here is a fraction (0–1), so we scale from typical
    # OpenCV-style value (e.g. 2.0) to skimage range
    clip_fraction = min(clip_limit / 100.0, 1.0)

    enhanced = equalize_adapthist(
        image,
        kernel_size=tile_grid[0],   # uses square kernel
        clip_limit=clip_fraction,
        nbins=256,
    )
    return enhanced.astype(np.float32)


def resize_image(
    image: np.ndarray,
    mask:  np.ndarray,
    target_size: tuple = (256, 256),
) -> tuple:
    """
    Resize image and mask to target_size.

    - Image uses bilinear interpolation (smooth)
    - Mask  uses nearest-neighbour (preserves binary labels)

    Parameters
    ----------
    image       : np.ndarray  float32, shape (H, W)
    mask        : np.ndarray  uint8,   shape (H, W)
    target_size : (H, W)

    Returns
    -------
    (image, mask) both resized to target_size
    """
    h, w = target_size
    resized_image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
    resized_mask  = cv2.resize(mask,  (w, h), interpolation=cv2.INTER_NEAREST)
    return resized_image.astype(np.float32), resized_mask.astype(np.uint8)


# ═══════════════════════════════════════════════════════════════
# Preprocessor class — combines all steps, driven by config.yaml
# ═══════════════════════════════════════════════════════════════

class Preprocessor:
    """
    Full MRI preprocessing pipeline.

    Each step can be individually toggled via config.yaml,
    which is the basis for the ablation study (Gap 1).

    Parameters
    ----------
    cfg : dict   loaded from config.yaml via load_config()

    Example
    -------
        prep = Preprocessor(cfg)
        processed_image, processed_mask = prep(raw_image, raw_mask)
    """

    def __init__(self, cfg: dict):
        p = cfg["preprocessing"]
        self.do_bias    = p["bias_correction"]
        self.do_norm    = p["normalization"]
        self.do_denoise = p["denoising"]
        self.do_clahe   = p["clahe"]
        self.clip_limit = p["clahe_clip_limit"]
        self.tile_grid  = tuple(p["clahe_tile_grid"])
        self.image_size = tuple(cfg["data"]["image_size"])

        # Log active steps
        active = []
        if self.do_bias:    active.append("N4ITK")
        if self.do_norm:    active.append("Z-score")
        if self.do_denoise: active.append("Gaussian")
        if self.do_clahe:   active.append("CLAHE")
        print(f"Preprocessor active steps: {' → '.join(active) if active else 'none (raw only)'}")

    def __call__(
        self,
        image: np.ndarray,
        mask:  np.ndarray = None,
    ) -> tuple:
        """
        Apply the full pipeline to one MRI slice.

        Parameters
        ----------
        image : np.ndarray  float32, shape (H, W)  range [0, 1]
        mask  : np.ndarray  uint8,   shape (H, W)  optional

        Returns
        -------
        (processed_image, processed_mask)
        processed_mask is None if no mask was passed in.
        """
        # Step 1 — Bias field correction
        if self.do_bias:
            image = bias_field_correction(image)

        # Step 2 — Z-score normalisation
        if self.do_norm:
            image = zscore_normalise(image)

        # Step 3 — Denoising
        if self.do_denoise:
            image = denoise(image, sigma=1.0)

        # Step 4 — CLAHE contrast enhancement
        if self.do_clahe:
            image = apply_clahe(image, self.clip_limit, self.tile_grid)

        # Step 5 — Resize (always applied)
        if mask is not None:
            image, mask = resize_image(image, mask, self.image_size)
        else:
            h, w = self.image_size
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)

        return image, mask


# ═══════════════════════════════════════════════════════════════
# Ablation helper — run pipeline with one step disabled at a time
# ═══════════════════════════════════════════════════════════════

def build_ablation_configs(base_cfg: dict) -> dict:
    """
    Build a dict of config variants for ablation study (Gap 1).

    Returns
    -------
    dict  { run_name: modified_cfg }

    Example keys:
        'full'          — all steps on
        'no_bias'       — bias correction off
        'no_norm'       — normalisation off
        'no_denoise'    — denoising off
        'no_clahe'      — CLAHE off
        'no_preproc'    — all steps off
    """
    import copy

    variants = {}

    # Full pipeline
    variants['full'] = copy.deepcopy(base_cfg)

    # Remove one step at a time
    ablate_map = {
        'no_bias':    'bias_correction',
        'no_norm':    'normalization',
        'no_denoise': 'denoising',
        'no_clahe':   'clahe',
    }
    for name, key in ablate_map.items():
        cfg_copy = copy.deepcopy(base_cfg)
        cfg_copy['preprocessing'][key] = False
        variants[name] = cfg_copy

    # All off
    cfg_none = copy.deepcopy(base_cfg)
    for key in ['bias_correction', 'normalization', 'denoising', 'clahe']:
        cfg_none['preprocessing'][key] = False
    variants['no_preproc'] = cfg_none

    return variants


# ═══════════════════════════════════════════════════════════════
# Batch preprocessing script
# Run with: python -m src.preprocess
# ═══════════════════════════════════════════════════════════════

def batch_preprocess(cfg: dict):
    """
    Load all raw .mat files, apply the pipeline, and save
    preprocessed arrays to data/processed/ as .npz files.

    Each .npz file contains:
        image : float32 (H, W)   preprocessed MRI slice
        mask  : uint8   (H, W)   binary tumour mask
        label : int              1=meningioma, 2=glioma, 3=pituitary

    .npz is used (not .npy) so image + mask stay together in
    one file — no risk of them getting out of sync.
    """
    preprocessor = Preprocessor(cfg)
    records      = collect_files(cfg["data"]["root"])
    out_dir      = Path(cfg["data"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nProcessing {len(records)} slices → {out_dir}")
    skipped = 0

    for rec in tqdm(records, desc="Preprocessing"):
        # Derive output path from input path, preserving label subfolder
        in_path  = Path(rec["path"])
        rel_path = in_path.relative_to(cfg["data"]["root"])           # e.g. 1/slice_001.mat
        out_path = out_dir / rel_path.with_suffix(".npz")             # e.g. processed/1/slice_001.npz
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Skip if already processed (re-run safe)
        if out_path.exists():
            skipped += 1
            continue

        # Load raw slice
        image, mask, label, _ = load_mat_file(str(in_path))

        # Apply pipeline
        proc_image, proc_mask = preprocessor(image, mask)

        # Save
        np.savez_compressed(
            str(out_path),
            image=proc_image,
            mask=proc_mask,
            label=np.array(label),
        )

    print(f"Done. {len(records) - skipped} processed, {skipped} skipped (already existed).")


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    batch_preprocess(cfg)