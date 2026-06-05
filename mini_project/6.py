"""
Q1-Level Preprocessing + Post-processing Search Pipeline
Brain Tumor Segmentation - Cheng Figshare Brain Tumor Dataset

Main purpose
------------
This script is designed to find the best preprocessing pipeline and the best
post-processing pipeline before doing advanced architecture search.

It uses a fixed fair baseline model:
    Basic U-Net + BCE loss + MRI + optional Soft-FCM guidance

Why fixed baseline?
-------------------
To scientifically isolate the effect of preprocessing and post-processing.
After this script finds the best pipelines, use those fixed settings for
architecture comparison.

Expected dataset folder
-----------------------
/home/iheart/computer_vision/computer_vision/mini_project/1512427/
    brainTumorDataPublic_1-766/
    brainTumorDataPublic_767-1532/
    brainTumorDataPublic_1533-2298/
    brainTumorDataPublic_2299-3064/
    cvind.mat  optional

Install
-------
pip install numpy pandas matplotlib opencv-python scikit-image scikit-fuzzy scipy h5py torch torchvision tqdm

Run
---
python q1_prepost_search_pipeline.py

Important quick-test settings
-----------------------------
For first test:
    CFG.FAST_DEBUG_MODE = True
    CFG.RUN_FULL_5_FOLD = False
    CFG.MAX_PREPROCESS_CANDIDATES = 10
    CFG.SEARCH_EPOCHS = 2

For final research:
    CFG.FAST_DEBUG_MODE = False
    CFG.RUN_FULL_5_FOLD = True
    CFG.MAX_PREPROCESS_CANDIDATES = 80 or more
    CFG.SEARCH_EPOCHS = 15 to 30
    CFG.FINAL_EPOCHS = 100
"""

# ============================================================
# Imports
# ============================================================

import os
import cv2
import math
import json
import random
import shutil
import warnings
from pathlib import Path
from datetime import datetime
from itertools import product
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm
from scipy.io import loadmat
from scipy import ndimage
from scipy.stats import ttest_rel, wilcoxon

from skimage import filters, feature, restoration, exposure
from skimage.measure import shannon_entropy, label as sk_label
from skimage.morphology import remove_small_objects, remove_small_holes, binary_closing, disk

try:
    import h5py
    H5PY_AVAILABLE = True
except Exception:
    H5PY_AVAILABLE = False

try:
    import skfuzzy as fuzz
    SKFUZZY_AVAILABLE = True
except Exception:
    SKFUZZY_AVAILABLE = False

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")


# ============================================================
# Configuration
# ============================================================

class CFG:
    # ---------------- paths ----------------
    DATASET_ROOT = r"/home/iheart/computer_vision/computer_vision/mini_project/1512427"
    RESULTS_DIR = r"/home/iheart/computer_vision/computer_vision/mini_project/results/q1_prepost_search"

    SUBFOLDERS = [
        "brainTumorDataPublic_1-766",
        "brainTumorDataPublic_767-1532",
        "brainTumorDataPublic_1533-2298",
        "brainTumorDataPublic_2299-3064",
    ]

    # ---------------- image / data ----------------
    IMG_SIZE = 256
    SEED = 42

    # ---------------- folds ----------------
    NUM_FOLDS = 5
    USE_CVIND_IF_AVAILABLE = True
    RUN_FULL_5_FOLD = False     # final=True; first test=False

    # ---------------- quick debug ----------------
    FAST_DEBUG_MODE = True      # final=False
    DEBUG_MAX_SAMPLES = 160

    # ---------------- baseline model settings ----------------
    USE_SOFT_FCM = True
    SEARCH_MODEL_NAME = "basic_unet"
    SEARCH_LOSS_NAME = "bce"

    BATCH_SIZE = 8
    NUM_WORKERS = 4
    SEARCH_EPOCHS = 2           # final: 15-30 for search
    FINAL_EPOCHS = 100
    PATIENCE = 8
    LR = 5e-5
    WEIGHT_DECAY = 1e-5
    GRAD_CLIP_NORM = 1.0

    # ---------------- search size controls ----------------
    # Preprocessing can explode combinatorially. Use a wide but controlled search.
    MAX_PREPROCESS_CANDIDATES = 20    # final: 80-200
    RANDOM_CANDIDATE_SEARCH = True
    TOP_K_PREPROCESS_FOR_FINAL = 5

    # ---------------- postprocess grid ----------------
    PREDICTION_THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.02), 2).tolist()
    POST_MIN_SIZE_GRID = [0, 50, 100, 200, 300, 500, 800]
    POST_HOLE_SIZE_GRID = [0, 50, 100, 300, 500, 800]
    POST_CLOSING_RADIUS_GRID = [0, 1, 2, 3, 4]
    POST_KEEP_LARGEST_GRID = [False, True]
    POST_PROB_SMOOTH_SIGMA_GRID = [0, 0.5, 1.0]
    MAX_POSTPROCESS_CANDIDATES = 1200

    # ---------------- FCM ----------------
    FCM_CLUSTERS = 5
    FCM_M = 2.0
    FCM_ERROR = 0.005
    FCM_MAXITER = 120
    FCM_FEATURES = ["image", "sobel", "entropy"]

    # ---------------- augmentation ----------------
    USE_AUGMENTATION = True
    AUG_PROB = 0.75
    SAVE_AUGMENTATION_EXAMPLES = True
    NUM_AUG_EXAMPLES = 12

    # ---------------- GPU ----------------
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = True
    CHANNELS_LAST = True
    USE_TF32 = True
    PIN_MEMORY = True
    PERSISTENT_WORKERS = True
    PREFETCH_FACTOR = 2
    DETERMINISTIC = False

    # ---------------- outputs ----------------
    SAVE_VISUAL_EXAMPLES = True
    SAVE_FIRST_N_PREPROCESS_FIGURES = 30
    SAVE_PREDICTION_FIGURES = True
    SAVE_FIRST_N_PREDICTIONS = 80


LABEL_NAMES = {1: "meningioma", 2: "glioma", 3: "pituitary"}
METRIC_COLS = [
    "dice", "iou", "sensitivity", "precision", "false_positive_rate",
    "hausdorff_distance", "hausdorff_95", "average_surface_distance", "boundary_f1"
]


# ============================================================
# Candidate dataclasses
# ============================================================

@dataclass(frozen=True)
class PreprocessCandidate:
    norm: str
    bias: str
    denoise: str
    contrast: str
    edge_enhance: str
    frequency: str
    tumor_guidance: str

    def name(self):
        return (
            f"norm={self.norm}__bias={self.bias}__den={self.denoise}__"
            f"con={self.contrast}__edge={self.edge_enhance}__freq={self.frequency}__tg={self.tumor_guidance}"
        )


@dataclass(frozen=True)
class PostprocessCandidate:
    threshold: float
    min_size: int
    hole_size: int
    closing_radius: int
    keep_largest: bool
    prob_smooth_sigma: float

    def name(self):
        return (
            f"thr={self.threshold:.2f}__min={self.min_size}__hole={self.hole_size}__"
            f"close={self.closing_radius}__largest={self.keep_largest}__smooth={self.prob_smooth_sigma}"
        )


# ============================================================
# Utility
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = CFG.DETERMINISTIC
    torch.backends.cudnn.benchmark = not CFG.DETERMINISTIC
    if CFG.USE_TF32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def print_gpu_info():
    print("\nGPU / CUDA status")
    print("-" * 70)
    print(f"Torch version     : {torch.__version__}")
    print(f"CUDA available    : {torch.cuda.is_available()}")
    print(f"Selected device   : {CFG.DEVICE}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        print(f"GPU name          : {props.name}")
        print(f"GPU memory        : {props.total_memory / (1024 ** 3):.2f} GB")
        print(f"AMP               : {CFG.USE_AMP}")
        print(f"channels_last     : {CFG.CHANNELS_LAST}")
    print("-" * 70)


def make_dirs():
    folders = [
        "00_dataset_summary",
        "01_preprocessing_search/candidate_examples",
        "01_preprocessing_search/best_pipeline_examples",
        "02_model_training/checkpoints",
        "02_model_training/training_curves",
        "02_model_training/augmentation_examples",
        "03_postprocessing_search",
        "04_predictions/probability_maps",
        "04_predictions/predicted_masks",
        "04_predictions/overlays",
        "04_predictions/comparisons",
        "04_predictions/best_cases",
        "04_predictions/worst_cases",
        "05_metrics/classwise",
        "05_metrics/foldwise",
        "06_figures",
        "07_final_summary",
    ]
    for f in folders:
        Path(CFG.RESULTS_DIR, f).mkdir(parents=True, exist_ok=True)


def normalize_intensity(img):
    img = img.astype(np.float32)
    mn, mx = float(np.min(img)), float(np.max(img))
    if mx - mn < 1e-8:
        return np.zeros_like(img, dtype=np.float32)
    return ((img - mn) / (mx - mn)).astype(np.float32)


def normalize_to_u8(img):
    return (normalize_intensity(img) * 255).astype(np.uint8)


def resize_image(img, size=256, is_mask=False):
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(img, (size, size), interpolation=interp)


def safe_name(text, max_len=180):
    keep = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789=_-."
    text = "".join(c if c in keep else "_" for c in str(text))
    return text[:max_len]


# ============================================================
# MATLAB loading
# ============================================================

def _mat_struct_get(obj, field_name):
    if hasattr(obj, field_name):
        return getattr(obj, field_name)
    if isinstance(obj, np.ndarray) and obj.dtype.names and field_name in obj.dtype.names:
        return obj[field_name]
    raise KeyError(f"Field not found in cjdata: {field_name}")


def _to_scalar(x):
    arr = np.array(x).squeeze()
    if arr.size == 0:
        return None
    return int(arr.item()) if arr.size == 1 else arr


def _to_scalar_h5(x):
    arr = np.array(x).squeeze()
    if arr.size == 0:
        return None
    if arr.size == 1:
        return int(arr.item())
    if arr.dtype.kind in {"u", "i"}:
        try:
            text = "".join(chr(int(v)) for v in arr.flatten()).strip()
            if text.isdigit():
                return int(text)
        except Exception:
            pass
    return arr


def load_cheng_mat_scipy(mat_path):
    data = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    cjdata = data["cjdata"]
    image = np.array(_mat_struct_get(cjdata, "image"), dtype=np.float32)
    tumor_mask = np.array(_mat_struct_get(cjdata, "tumorMask"), dtype=np.float32)
    label = int(_to_scalar(_mat_struct_get(cjdata, "label")))
    pid = int(_to_scalar(_mat_struct_get(cjdata, "PID")))
    return {"image": image, "tumor_mask": tumor_mask, "label": label, "pid": pid}


def load_cheng_mat_h5py(mat_path):
    if not H5PY_AVAILABLE:
        raise RuntimeError("h5py is required for MATLAB v7.3 files")
    with h5py.File(mat_path, "r") as f:
        cjdata = f["cjdata"]
        image = np.array(cjdata["image"]).T.astype(np.float32)
        tumor_mask = np.array(cjdata["tumorMask"]).T.astype(np.float32)
        label = int(_to_scalar_h5(cjdata["label"]))
        pid = int(_to_scalar_h5(cjdata["PID"]))
    return {"image": image, "tumor_mask": tumor_mask, "label": label, "pid": pid}


def load_cheng_mat(mat_path):
    try:
        return load_cheng_mat_scipy(mat_path)
    except NotImplementedError:
        return load_cheng_mat_h5py(mat_path)
    except Exception as e:
        raise RuntimeError(f"Failed to read {mat_path}: {e}")


def _load_cvind_scipy(cvind_path):
    data = loadmat(cvind_path, squeeze_me=True, struct_as_record=False)
    keys = [k for k in data.keys() if not k.startswith("__")]
    for key in keys:
        arr = np.array(data[key]).squeeze()
        if arr.size > 0:
            return arr
    return None


def _load_cvind_h5py(cvind_path):
    if not H5PY_AVAILABLE:
        return None
    with h5py.File(cvind_path, "r") as f:
        for key in f.keys():
            arr = np.array(f[key]).squeeze()
            if arr.size > 0:
                return arr
    return None


# ============================================================
# Dataset table and split
# ============================================================

def build_dataset_table():
    records = []
    root = Path(CFG.DATASET_ROOT)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    for sub in CFG.SUBFOLDERS:
        folder = root / sub
        if not folder.exists():
            print(f"WARNING: Missing folder: {folder}")
            continue
        files = sorted(folder.glob("*.mat"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
        for p in tqdm(files, desc=f"Scanning {sub}"):
            try:
                sample = load_cheng_mat(p)
                rec = {
                    "file_id": p.stem,
                    "file_index": int(p.stem) if p.stem.isdigit() else -1,
                    "file_name": p.name,
                    "mat_path": str(p),
                    "subfolder": sub,
                    "label": int(sample["label"]),
                    "label_name": LABEL_NAMES.get(int(sample["label"]), "unknown"),
                    "pid": int(sample["pid"]),
                    "image_shape": str(sample["image"].shape),
                    "mask_shape": str(sample["tumor_mask"].shape),
                    "status": "ok",
                    "error": "",
                }
            except Exception as e:
                rec = {
                    "file_id": p.stem,
                    "file_index": int(p.stem) if p.stem.isdigit() else -1,
                    "file_name": p.name,
                    "mat_path": str(p),
                    "subfolder": sub,
                    "label": np.nan,
                    "label_name": "unknown",
                    "pid": np.nan,
                    "image_shape": "",
                    "mask_shape": "",
                    "status": "error",
                    "error": str(e),
                }
            records.append(rec)

    df = pd.DataFrame(records)
    df.to_csv(Path(CFG.RESULTS_DIR, "00_dataset_summary/dataset_info.csv"), index=False)
    df = df[df["status"] == "ok"].copy().reset_index(drop=True)
    if len(df) == 0:
        raise RuntimeError("No valid .mat files found.")

    if CFG.FAST_DEBUG_MODE:
        df = df.sample(n=min(CFG.DEBUG_MAX_SAMPLES, len(df)), random_state=CFG.SEED).reset_index(drop=True)

    df.groupby(["label", "label_name"]).size().reset_index(name="count").to_csv(
        Path(CFG.RESULTS_DIR, "00_dataset_summary/class_distribution.csv"), index=False
    )
    df.groupby("pid").size().reset_index(name="num_slices").to_csv(
        Path(CFG.RESULTS_DIR, "00_dataset_summary/patient_slice_distribution.csv"), index=False
    )
    return df


def try_load_cvind(df):
    cvind_path = Path(CFG.DATASET_ROOT, "cvind.mat")
    if not CFG.USE_CVIND_IF_AVAILABLE or not cvind_path.exists():
        return None
    try:
        try:
            cv = _load_cvind_scipy(cvind_path)
        except NotImplementedError:
            cv = _load_cvind_h5py(cvind_path)
        if cv is None:
            return None
        mapped = df.copy()
        mapped["cv_fold"] = mapped["file_index"].apply(
            lambda idx: int(cv[int(idx) - 1]) if 1 <= int(idx) <= len(cv) else np.nan
        )
        if mapped["cv_fold"].isna().any():
            return None
        mapped.to_csv(Path(CFG.RESULTS_DIR, "00_dataset_summary/cvind_fold_mapping.csv"), index=False)
        print("cvind.mat loaded successfully.")
        return mapped
    except Exception as e:
        print(f"Could not load cvind.mat. Fallback to patient-wise folds. Reason: {e}")
        return None


def create_patientwise_folds(df, num_folds=5):
    df = df.copy()
    pids = df["pid"].dropna().unique().tolist()
    random.Random(CFG.SEED).shuffle(pids)
    pid_to_fold = {pid: (i % num_folds) + 1 for i, pid in enumerate(pids)}
    df["cv_fold"] = df["pid"].map(pid_to_fold)
    df.to_csv(Path(CFG.RESULTS_DIR, "00_dataset_summary/patientwise_5fold_mapping.csv"), index=False)
    df.groupby(["cv_fold", "label", "label_name"]).size().reset_index(name="count").to_csv(
        Path(CFG.RESULTS_DIR, "00_dataset_summary/fold_class_distribution.csv"), index=False
    )
    return df


def get_fold_data(df, test_fold):
    val_fold = (test_fold % CFG.NUM_FOLDS) + 1
    test_df = df[df["cv_fold"] == test_fold].reset_index(drop=True)
    val_df = df[df["cv_fold"] == val_fold].reset_index(drop=True)
    train_df = df[(df["cv_fold"] != test_fold) & (df["cv_fold"] != val_fold)].reset_index(drop=True)
    return train_df, val_df, test_df


# ============================================================
# Preprocessing methods
# ============================================================

def foreground_mask_otsu(img):
    img_u8 = normalize_to_u8(img)
    blur = cv2.GaussianBlur(img_u8, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ndimage.binary_fill_holes(mask).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = (lab == largest).astype(np.uint8)
    return mask.astype(np.float32)


def norm_minmax(img, fg=None):
    return normalize_intensity(img)


def norm_zscore(img, fg=None):
    img = img.astype(np.float32)
    vals = img[fg > 0] if fg is not None and fg.sum() > 20 else img.reshape(-1)
    z = (img - vals.mean()) / (vals.std() + 1e-8)
    z = np.clip(z, -3, 3)
    return normalize_intensity(z)


def norm_robust(img, fg=None, low=1, high=99):
    img = img.astype(np.float32)
    vals = img[fg > 0] if fg is not None and fg.sum() > 20 else img.reshape(-1)
    lo, hi = np.percentile(vals, low), np.percentile(vals, high)
    img = np.clip(img, lo, hi)
    return ((img - lo) / (hi - lo + 1e-8)).astype(np.float32)


def norm_hist_match_like(img, fg=None):
    # lightweight pseudo-Nyul/histogram standardization using equalized CDF.
    img = normalize_intensity(img)
    out = exposure.equalize_adapthist(img, clip_limit=0.01)
    return normalize_intensity(out)


def apply_norm(img, fg, method):
    if method == "minmax":
        return norm_minmax(img, fg)
    if method == "zscore_fg":
        return norm_zscore(img, fg)
    if method == "robust_1_99":
        return norm_robust(img, fg, 1, 99)
    if method == "robust_05_995":
        return norm_robust(img, fg, 0.5, 99.5)
    if method == "hist_match_like":
        return norm_hist_match_like(img, fg)
    return normalize_intensity(img)


def homomorphic_correction(img, sigma=30):
    img = normalize_intensity(img)
    log_img = np.log1p(img)
    bias = cv2.GaussianBlur(log_img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    out = np.expm1(log_img - bias)
    out = np.maximum(out, 0)
    return normalize_intensity(out)


def retinex_correction(img, sigma=20):
    img = normalize_intensity(img) + 1e-6
    blur = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma) + 1e-6
    out = np.log(img) - np.log(blur)
    return normalize_intensity(out)


def polynomial_bias_correction(img, fg=None):
    # fast approximate bias removal by large Gaussian background subtraction.
    img = normalize_intensity(img)
    bg = cv2.GaussianBlur(img, (0, 0), sigmaX=45, sigmaY=45)
    out = img - bg + np.mean(bg)
    return normalize_intensity(out)


def apply_bias(img, method):
    if method == "homomorphic":
        return homomorphic_correction(img)
    if method == "retinex":
        return retinex_correction(img)
    if method == "poly_gaussian":
        return polynomial_bias_correction(img)
    return img.astype(np.float32)


def apply_denoise(img, method):
    img = normalize_intensity(img)
    img_u8 = normalize_to_u8(img)
    if method == "median3":
        return cv2.medianBlur(img_u8, 3).astype(np.float32) / 255.0
    if method == "median5":
        return cv2.medianBlur(img_u8, 5).astype(np.float32) / 255.0
    if method == "gaussian3":
        return cv2.GaussianBlur(img, (3, 3), 0).astype(np.float32)
    if method == "gaussian5":
        return cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32)
    if method == "bilateral":
        return cv2.bilateralFilter(img_u8, 5, 50, 50).astype(np.float32) / 255.0
    if method == "nlm":
        return cv2.fastNlMeansDenoising(img_u8, None, h=8, templateWindowSize=7, searchWindowSize=21).astype(np.float32) / 255.0
    if method == "tv":
        return normalize_intensity(restoration.denoise_tv_chambolle(img, weight=0.08))
    if method == "wavelet":
        try:
            return normalize_intensity(restoration.denoise_wavelet(img, channel_axis=None, rescale_sigma=True))
        except Exception:
            return img
    return img.astype(np.float32)


def apply_contrast(img, method):
    img = normalize_intensity(img)
    if method.startswith("clahe"):
        clip = float(method.replace("clahe", ""))
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        return clahe.apply(normalize_to_u8(img)).astype(np.float32) / 255.0
    if method == "hist_equalize":
        return normalize_intensity(cv2.equalizeHist(normalize_to_u8(img)).astype(np.float32))
    if method == "gamma_08":
        return normalize_intensity(np.power(img, 0.8))
    if method == "gamma_12":
        return normalize_intensity(np.power(img, 1.2))
    if method == "log_compress":
        return normalize_intensity(np.log1p(img))
    return img.astype(np.float32)


def apply_edge_enhance(img, method):
    img = normalize_intensity(img)
    if method == "unsharp":
        blur = cv2.GaussianBlur(img, (0, 0), 1.0)
        return normalize_intensity(img + 0.8 * (img - blur))
    if method == "laplacian_add":
        lap = cv2.Laplacian(img, cv2.CV_32F)
        return normalize_intensity(img + 0.25 * lap)
    if method == "sobel_add":
        sob = filters.sobel(img)
        return normalize_intensity(img + 0.35 * sob)
    return img.astype(np.float32)


def apply_frequency_enhance(img, method):
    img = normalize_intensity(img)
    if method == "fft_highboost":
        blur = cv2.GaussianBlur(img, (0, 0), 3.0)
        high = img - blur
        return normalize_intensity(img + 0.7 * high)
    if method == "gabor_mean":
        responses = []
        for theta in [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]:
            real, _ = filters.gabor(img, frequency=0.15, theta=theta)
            responses.append(real)
        g = np.mean(responses, axis=0)
        return normalize_intensity(0.8 * img + 0.2 * normalize_intensity(g))
    if method == "wavelet_like":
        low = cv2.GaussianBlur(img, (0, 0), 2.0)
        mid = cv2.GaussianBlur(img, (0, 0), 0.8) - low
        return normalize_intensity(img + 0.5 * mid)
    return img.astype(np.float32)


def fcm_like_guidance_fast(img):
    # Simple fast tumor-likelihood proxy used only inside preprocessing search.
    img = normalize_intensity(img)
    sob = filters.sobel(img)
    ent = filters.rank.entropy(normalize_to_u8(img), np.ones((7, 7), dtype=np.uint8))
    ent = normalize_intensity(ent)
    score = normalize_intensity(0.60 * img + 0.25 * sob + 0.15 * ent)
    return score


def apply_tumor_guided_enhance(img, method):
    img = normalize_intensity(img)
    if method == "soft_roi_boost":
        guide = fcm_like_guidance_fast(img)
        return normalize_intensity(img * (0.85 + 0.30 * guide))
    if method == "entropy_roi_boost":
        ent = filters.rank.entropy(normalize_to_u8(img), np.ones((9, 9), dtype=np.uint8))
        ent = normalize_intensity(ent)
        return normalize_intensity(img + 0.20 * ent)
    if method == "edge_roi_boost":
        sob = filters.sobel(img)
        return normalize_intensity(img + 0.20 * sob)
    return img.astype(np.float32)


def preprocess_image(raw_image, raw_mask, candidate: PreprocessCandidate, save_path=None):
    img = resize_image(raw_image, CFG.IMG_SIZE, is_mask=False)
    mask = resize_image(raw_mask, CFG.IMG_SIZE, is_mask=True)
    mask = (mask > 0).astype(np.float32)

    fg = foreground_mask_otsu(img)
    p1 = apply_norm(img, fg, candidate.norm)
    p2 = apply_bias(p1, candidate.bias)
    p3 = apply_denoise(p2, candidate.denoise)
    p4 = apply_contrast(p3, candidate.contrast)
    p5 = apply_edge_enhance(p4, candidate.edge_enhance)
    p6 = apply_frequency_enhance(p5, candidate.frequency)
    p7 = apply_tumor_guided_enhance(p6, candidate.tumor_guidance)
    out = normalize_intensity(p7)

    if save_path is not None:
        fig, ax = plt.subplots(1, 8, figsize=(24, 4))
        panels = [img, fg, p1, p2, p3, p4, p6, out]
        titles = ["Raw", "FG", candidate.norm, candidate.bias, candidate.denoise, candidate.contrast, candidate.frequency, "Final"]
        for a, im, t in zip(ax, panels, titles):
            a.imshow(im, cmap="gray")
            a.set_title(t, fontsize=8)
            a.axis("off")
        plt.tight_layout()
        plt.savefig(save_path, dpi=220)
        plt.close()

    return out.astype(np.float32), mask.astype(np.float32)


def generate_preprocess_candidates():
    norms = ["minmax", "zscore_fg", "robust_1_99", "robust_05_995", "hist_match_like"]
    biases = ["none", "homomorphic", "retinex", "poly_gaussian"]
    denoises = ["none", "median3", "median5", "gaussian3", "gaussian5", "bilateral", "nlm", "tv", "wavelet"]
    contrasts = ["none", "clahe1", "clahe2", "clahe3", "hist_equalize", "gamma_08", "gamma_12", "log_compress"]
    edges = ["none", "unsharp", "laplacian_add", "sobel_add"]
    freqs = ["none", "fft_highboost", "gabor_mean", "wavelet_like"]
    tumor_guidance = ["none", "soft_roi_boost", "entropy_roi_boost", "edge_roi_boost"]

    all_candidates = [PreprocessCandidate(*x) for x in product(norms, biases, denoises, contrasts, edges, freqs, tumor_guidance)]

    # Force include sensible baselines and strong candidates.
    priority = [
        PreprocessCandidate("minmax", "none", "none", "none", "none", "none", "none"),
        PreprocessCandidate("robust_1_99", "none", "none", "none", "none", "none", "none"),
        PreprocessCandidate("robust_1_99", "homomorphic", "nlm", "clahe2", "none", "none", "none"),
        PreprocessCandidate("robust_1_99", "homomorphic", "nlm", "clahe2", "unsharp", "none", "soft_roi_boost"),
        PreprocessCandidate("robust_05_995", "retinex", "bilateral", "clahe1", "sobel_add", "wavelet_like", "edge_roi_boost"),
        PreprocessCandidate("zscore_fg", "poly_gaussian", "tv", "gamma_08", "laplacian_add", "fft_highboost", "entropy_roi_boost"),
    ]

    if CFG.RANDOM_CANDIDATE_SEARCH:
        rnd = random.Random(CFG.SEED)
        remaining = [c for c in all_candidates if c not in priority]
        rnd.shuffle(remaining)
        selected = priority + remaining[:max(0, CFG.MAX_PREPROCESS_CANDIDATES - len(priority))]
        return selected

    return all_candidates[:CFG.MAX_PREPROCESS_CANDIDATES]


# ============================================================
# Feature extraction and soft FCM
# ============================================================

def extract_feature_maps(img):
    img = normalize_intensity(img)
    sobel = filters.sobel(img).astype(np.float32)
    ent = filters.rank.entropy(normalize_to_u8(img), np.ones((9, 9), dtype=np.uint8))
    ent = normalize_intensity(ent).astype(np.float32)
    lap = normalize_intensity(np.abs(cv2.Laplacian(normalize_to_u8(img), cv2.CV_32F))).astype(np.float32)
    return {"image": img, "sobel": sobel, "entropy": ent, "laplacian": lap}


def compute_soft_fcm(img):
    feats = extract_feature_maps(img)
    stack_list = []
    for key in CFG.FCM_FEATURES:
        if key in feats:
            stack_list.append(feats[key])
    if len(stack_list) == 0:
        stack_list = [img]
    stacked = np.stack(stack_list, axis=-1)
    h, w, c = stacked.shape

    if SKFUZZY_AVAILABLE:
        data = stacked.reshape((-1, c)).T
        _, u, _, _, _, _, _ = fuzz.cluster.cmeans(
            data, c=CFG.FCM_CLUSTERS, m=CFG.FCM_M,
            error=CFG.FCM_ERROR, maxiter=CFG.FCM_MAXITER,
            init=None, seed=CFG.SEED
        )
        # Choose cluster with highest intensity-weighted membership.
        scores = []
        flat_img = img.reshape(-1)
        for k in range(CFG.FCM_CLUSTERS):
            mem = u[k]
            score = float(np.sum(mem * flat_img) / (np.sum(mem) + 1e-8))
            scores.append(score)
        best = int(np.argmax(scores))
        membership = u[best].reshape(h, w).astype(np.float32)
    else:
        membership = fcm_like_guidance_fast(img).astype(np.float32)

    membership = cv2.GaussianBlur(membership, (5, 5), 0)
    return normalize_intensity(membership).astype(np.float32)


# ============================================================
# Data augmentation and Dataset
# ============================================================

def augment_sample(image, mask, fcm=None):
    if random.random() > CFG.AUG_PROB:
        return image, mask, fcm

    if random.random() < 0.5:
        image = np.fliplr(image).copy()
        mask = np.fliplr(mask).copy()
        if fcm is not None:
            fcm = np.fliplr(fcm).copy()

    if random.random() < 0.5:
        image = np.flipud(image).copy()
        mask = np.flipud(mask).copy()
        if fcm is not None:
            fcm = np.flipud(fcm).copy()

    if random.random() < 0.6:
        angle = random.uniform(-15, 15)
        h, w = image.shape
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
        if fcm is not None:
            fcm = cv2.warpAffine(fcm, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    if random.random() < 0.5:
        image = np.clip(image * random.uniform(0.85, 1.15) + random.uniform(-0.08, 0.08), 0, 1)

    if random.random() < 0.3:
        image = np.clip(image + np.random.normal(0, 0.025, image.shape).astype(np.float32), 0, 1)

    return image.astype(np.float32), (mask > 0.5).astype(np.float32), None if fcm is None else fcm.astype(np.float32)


class BrainTumorDataset(Dataset):
    def __init__(self, dataframe, preprocess_candidate: PreprocessCandidate, use_soft_fcm=True, augment=False):
        self.df = dataframe.reset_index(drop=True)
        self.pre = preprocess_candidate
        self.use_soft_fcm = use_soft_fcm
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sample = load_cheng_mat(row["mat_path"])
        img, mask = preprocess_image(sample["image"], sample["tumor_mask"], self.pre)
        fcm = compute_soft_fcm(img) if self.use_soft_fcm else None
        if self.augment and CFG.USE_AUGMENTATION:
            img, mask, fcm = augment_sample(img, mask, fcm)
        if self.use_soft_fcm:
            x = np.stack([img, fcm], axis=0)
        else:
            x = img[None, ...]
        y = mask[None, ...]
        return {
            "image": torch.tensor(x, dtype=torch.float32),
            "mask": torch.tensor(y, dtype=torch.float32),
            "file_id": str(row["file_id"]),
            "pid": int(row["pid"]),
            "label": int(row["label"]),
        }


def create_dataloader(ds, batch_size, shuffle):
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": CFG.NUM_WORKERS,
        "pin_memory": CFG.PIN_MEMORY and CFG.DEVICE == "cuda",
    }
    if CFG.NUM_WORKERS > 0:
        kwargs["persistent_workers"] = CFG.PERSISTENT_WORKERS
        kwargs["prefetch_factor"] = CFG.PREFETCH_FACTOR
    return DataLoader(ds, **kwargs)


def move_batch_to_device(batch):
    images = batch["image"].to(CFG.DEVICE, non_blocking=True)
    masks = batch["mask"].to(CFG.DEVICE, non_blocking=True)
    if CFG.CHANNELS_LAST and CFG.DEVICE == "cuda":
        images = images.contiguous(memory_format=torch.channels_last)
    return images, masks


# ============================================================
# Model
# ============================================================

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)


class BasicUNet(nn.Module):
    def __init__(self, in_channels=2, base=64, dropout=0.1):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, base, dropout)
        self.enc2 = DoubleConv(base, base * 2, dropout)
        self.enc3 = DoubleConv(base * 2, base * 4, dropout)
        self.enc4 = DoubleConv(base * 4, base * 8, dropout)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(base * 8, base * 16, dropout)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, 2)
        self.dec4 = DoubleConv(base * 16, base * 8, dropout)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.dec3 = DoubleConv(base * 8, base * 4, dropout)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.dec2 = DoubleConv(base * 4, base * 2, dropout)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.dec1 = DoubleConv(base * 2, base, dropout)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


def build_model(in_channels):
    return BasicUNet(in_channels=in_channels, base=64, dropout=0.1)


# ============================================================
# Losses and metrics
# ============================================================

class DiceLoss(nn.Module):
    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = eps
    def forward(self, logits, targets):
        p = torch.sigmoid(logits).reshape(-1)
        t = targets.reshape(-1)
        inter = (p * t).sum()
        dice = (2 * inter + self.eps) / (p.sum() + t.sum() + self.eps)
        return 1 - dice


class BCEDiceLoss(nn.Module):
    def __init__(self, alpha=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.alpha = alpha
    def forward(self, logits, targets):
        return self.alpha * self.bce(logits, targets) + (1 - self.alpha) * self.dice(logits, targets)


def get_loss(name):
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "bce_dice":
        return BCEDiceLoss(alpha=0.5)
    if name == "dice":
        return DiceLoss()
    raise ValueError(name)


def compute_surface_distances(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if pred.sum() == 0 and gt.sum() == 0:
        return np.array([0.0])
    if pred.sum() == 0 or gt.sum() == 0:
        return np.array([np.inf])
    pred_border = pred ^ ndimage.binary_erosion(pred)
    gt_border = gt ^ ndimage.binary_erosion(gt)
    if pred_border.sum() == 0 or gt_border.sum() == 0:
        return np.array([np.inf])
    dt_gt = ndimage.distance_transform_edt(~gt_border)
    dt_pred = ndimage.distance_transform_edt(~pred_border)
    return np.concatenate([dt_gt[pred_border], dt_pred[gt_border]])


def boundary_f1_score(pred, gt, tolerance=2):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0
    pred_b = pred ^ ndimage.binary_erosion(pred)
    gt_b = gt ^ ndimage.binary_erosion(gt)
    if pred_b.sum() == 0 or gt_b.sum() == 0:
        return 0.0
    dt_gt = ndimage.distance_transform_edt(~gt_b)
    dt_pred = ndimage.distance_transform_edt(~pred_b)
    precision = ((dt_gt <= tolerance) & pred_b).sum() / (pred_b.sum() + 1e-7)
    recall = ((dt_pred <= tolerance) & gt_b).sum() / (gt_b.sum() + 1e-7)
    return float((2 * precision * recall) / (precision + recall + 1e-7))


def compute_metrics(pred, gt, eps=1e-7):
    pred = (pred >= 0.5).astype(np.float32)
    gt = (gt >= 0.5).astype(np.float32)
    tp = np.sum((pred == 1) & (gt == 1))
    tn = np.sum((pred == 0) & (gt == 0))
    fp = np.sum((pred == 1) & (gt == 0))
    fn = np.sum((pred == 0) & (gt == 1))
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    sens = (tp + eps) / (tp + fn + eps)
    prec = (tp + eps) / (tp + fp + eps)
    fpr = (fp + eps) / (fp + tn + eps)
    dist = compute_surface_distances(pred, gt)
    if np.isinf(dist).any():
        hd = hd95 = asd = np.inf
    else:
        hd = float(np.max(dist))
        hd95 = float(np.percentile(dist, 95))
        asd = float(np.mean(dist))
    return {
        "dice": float(dice), "iou": float(iou), "sensitivity": float(sens),
        "precision": float(prec), "false_positive_rate": float(fpr),
        "hausdorff_distance": hd, "hausdorff_95": hd95,
        "average_surface_distance": asd,
        "boundary_f1": boundary_f1_score(pred, gt),
        "tp": float(tp), "tn": float(tn), "fp": float(fp), "fn": float(fn),
    }


def composite_score(metrics):
    # Higher is better. Penalize HD95, reward Dice and Boundary F1.
    dice = metrics.get("dice", 0)
    bf1 = metrics.get("boundary_f1", 0)
    hd95 = metrics.get("hausdorff_95", np.inf)
    hd_term = 1.0 / (1.0 + (0 if np.isinf(hd95) else hd95))
    return float(0.55 * dice + 0.30 * bf1 + 0.15 * hd_term)


# ============================================================
# Training and prediction helpers
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, scaler):
    model.train()
    total = 0.0
    amp = CFG.USE_AMP and CFG.DEVICE == "cuda"
    for batch in tqdm(loader, desc="Train", leave=False):
        x, y = move_batch_to_device(batch)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.GRAD_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()
        total += float(loss.item())
    return total / max(len(loader), 1)


def validate_model(model, loader, criterion):
    model.eval()
    total = 0.0
    rows = []
    amp = CFG.USE_AMP and CFG.DEVICE == "cuda"
    with torch.no_grad():
        for batch in tqdm(loader, desc="Val", leave=False):
            x, y = move_batch_to_device(batch)
            with torch.cuda.amp.autocast(enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            total += float(loss.item())
            probs = torch.sigmoid(logits.float()).cpu().numpy()
            gt = y.cpu().numpy()
            for i in range(probs.shape[0]):
                pred = (probs[i, 0] >= 0.5).astype(np.float32)
                rows.append(compute_metrics(pred, gt[i, 0]))
    df = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    avg = df[METRIC_COLS].mean().to_dict()
    avg["composite_score"] = composite_score(avg)
    return total / max(len(loader), 1), avg


def train_baseline(train_df, val_df, pre_candidate, epochs, fold_id, experiment_name):
    in_ch = 2 if CFG.USE_SOFT_FCM else 1
    train_ds = BrainTumorDataset(train_df, pre_candidate, use_soft_fcm=CFG.USE_SOFT_FCM, augment=True)
    val_ds = BrainTumorDataset(val_df, pre_candidate, use_soft_fcm=CFG.USE_SOFT_FCM, augment=False)
    train_loader = create_dataloader(train_ds, CFG.BATCH_SIZE, shuffle=True)
    val_loader = create_dataloader(val_ds, CFG.BATCH_SIZE, shuffle=False)

    model = build_model(in_ch).to(CFG.DEVICE)
    if CFG.CHANNELS_LAST and CFG.DEVICE == "cuda":
        model = model.to(memory_format=torch.channels_last)

    criterion = get_loss(CFG.SEARCH_LOSS_NAME)
    optimizer = optim.AdamW(model.parameters(), lr=CFG.LR, weight_decay=CFG.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    scaler = torch.cuda.amp.GradScaler(enabled=(CFG.USE_AMP and CFG.DEVICE == "cuda"))

    best_score = -1
    best_path = Path(CFG.RESULTS_DIR, "02_model_training/checkpoints", f"{safe_name(experiment_name)}_fold{fold_id}.pth")
    logs = []
    patience = 0

    for ep in range(1, epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler)
        val_loss, val_metrics = validate_model(model, val_loader, criterion)
        scheduler.step(val_metrics["composite_score"])
        log = {
            "epoch": ep, "fold": fold_id, "experiment": experiment_name,
            "train_loss": tr_loss, "val_loss": val_loss, **{f"val_{k}": v for k, v in val_metrics.items()}
        }
        logs.append(log)
        print(log)
        if val_metrics["composite_score"] > best_score:
            best_score = val_metrics["composite_score"]
            torch.save(model.state_dict(), best_path)
            patience = 0
        else:
            patience += 1
            if patience >= CFG.PATIENCE:
                print(f"Early stopping at epoch {ep}")
                break

    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=CFG.DEVICE))
    logs_df = pd.DataFrame(logs)
    logs_df.to_csv(Path(CFG.RESULTS_DIR, "02_model_training", f"logs_{safe_name(experiment_name)}_fold{fold_id}.csv"), index=False)
    return model, logs_df, best_path


def collect_probabilities(model, df, pre_candidate, fold_id, split_name, max_save=0):
    ds = BrainTumorDataset(df, pre_candidate, use_soft_fcm=CFG.USE_SOFT_FCM, augment=False)
    loader = create_dataloader(ds, batch_size=1, shuffle=False)
    rows = []
    model.eval()
    amp = CFG.USE_AMP and CFG.DEVICE == "cuda"

    with torch.no_grad():
        for idx, batch in enumerate(tqdm(loader, desc=f"Predict {split_name} fold {fold_id}")):
            x, y = move_batch_to_device(batch)
            with torch.cuda.amp.autocast(enabled=amp):
                logits = model(x)
            prob = torch.sigmoid(logits.float()).cpu().numpy()[0, 0]
            gt = y.cpu().numpy()[0, 0]
            inp = x.cpu().numpy()[0, 0]
            file_id = str(batch["file_id"][0])
            label = int(batch["label"][0])
            pid = int(batch["pid"][0])
            rows.append({
                "fold": fold_id, "split": split_name, "file_id": file_id, "pid": pid,
                "label": label, "label_name": LABEL_NAMES.get(label, "unknown"),
                "prob": prob, "gt": gt, "image": inp,
            })
            if CFG.SAVE_PREDICTION_FIGURES and idx < max_save:
                cv2.imwrite(str(Path(CFG.RESULTS_DIR, "04_predictions/probability_maps", f"{split_name}_fold{fold_id}_{file_id}.png")), normalize_to_u8(prob))
    return rows


# ============================================================
# Post-processing search
# ============================================================

def postprocess_probability(prob, candidate: PostprocessCandidate):
    prob = prob.astype(np.float32)
    if candidate.prob_smooth_sigma > 0:
        prob = cv2.GaussianBlur(prob, (0, 0), sigmaX=candidate.prob_smooth_sigma, sigmaY=candidate.prob_smooth_sigma)
    mask = prob >= candidate.threshold
    if candidate.min_size > 0:
        mask = remove_small_objects(mask.astype(bool), min_size=candidate.min_size)
    if candidate.hole_size > 0:
        mask = remove_small_holes(mask.astype(bool), area_threshold=candidate.hole_size)
    if candidate.closing_radius > 0:
        mask = binary_closing(mask.astype(bool), disk(candidate.closing_radius))
    if candidate.keep_largest:
        lab = sk_label(mask.astype(bool))
        if lab.max() > 0:
            counts = np.bincount(lab.ravel())
            counts[0] = 0
            largest = counts.argmax()
            mask = lab == largest
    return mask.astype(np.float32)


def generate_postprocess_candidates():
    all_candidates = [
        PostprocessCandidate(*x)
        for x in product(
            CFG.PREDICTION_THRESHOLDS,
            CFG.POST_MIN_SIZE_GRID,
            CFG.POST_HOLE_SIZE_GRID,
            CFG.POST_CLOSING_RADIUS_GRID,
            CFG.POST_KEEP_LARGEST_GRID,
            CFG.POST_PROB_SMOOTH_SIGMA_GRID,
        )
    ]
    # Always include basic threshold-only candidates.
    priority = [PostprocessCandidate(t, 0, 0, 0, False, 0) for t in CFG.PREDICTION_THRESHOLDS]
    if len(all_candidates) <= CFG.MAX_POSTPROCESS_CANDIDATES:
        return all_candidates
    rnd = random.Random(CFG.SEED)
    remaining = [c for c in all_candidates if c not in priority]
    rnd.shuffle(remaining)
    return priority + remaining[:max(0, CFG.MAX_POSTPROCESS_CANDIDATES - len(priority))]


def search_postprocessing(val_probs, fold_id, experiment_name):
    candidates = generate_postprocess_candidates()
    rows = []
    print(f"Post-processing candidates: {len(candidates)}")
    for cand in tqdm(candidates, desc=f"Postprocess search fold {fold_id}"):
        metric_rows = []
        for item in val_probs:
            pred = postprocess_probability(item["prob"], cand)
            metric_rows.append(compute_metrics(pred, item["gt"]))
        mdf = pd.DataFrame(metric_rows).replace([np.inf, -np.inf], np.nan)
        mean_metrics = mdf[METRIC_COLS].mean().to_dict()
        row = {
            "fold": fold_id,
            "experiment": experiment_name,
            **asdict(cand),
            **{f"mean_{k}": v for k, v in mean_metrics.items()},
            "composite_score": composite_score(mean_metrics),
        }
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("composite_score", ascending=False).reset_index(drop=True)
    out.to_csv(Path(CFG.RESULTS_DIR, "03_postprocessing_search", f"postprocessing_search_results_fold{fold_id}_{safe_name(experiment_name)}.csv"), index=False)
    best = out.iloc[0]
    best_cand = PostprocessCandidate(
        threshold=float(best["threshold"]),
        min_size=int(best["min_size"]),
        hole_size=int(best["hole_size"]),
        closing_radius=int(best["closing_radius"]),
        keep_largest=bool(best["keep_largest"]),
        prob_smooth_sigma=float(best["prob_smooth_sigma"]),
    )
    return best_cand, out


# ============================================================
# Evaluation and output figures
# ============================================================

def evaluate_probability_items(prob_items, post_candidate, fold_id, experiment_name, save_examples=True):
    rows = []
    for idx, item in enumerate(prob_items):
        pred = postprocess_probability(item["prob"], post_candidate)
        metrics = compute_metrics(pred, item["gt"])
        row = {
            "fold": fold_id,
            "experiment": experiment_name,
            "file_id": item["file_id"],
            "pid": item["pid"],
            "label": item["label"],
            "label_name": item["label_name"],
            **asdict(post_candidate),
            **metrics,
        }
        rows.append(row)

        if save_examples and CFG.SAVE_PREDICTION_FIGURES and idx < CFG.SAVE_FIRST_N_PREDICTIONS:
            file_id = item["file_id"]
            cv2.imwrite(str(Path(CFG.RESULTS_DIR, "04_predictions/predicted_masks", f"{experiment_name}_fold{fold_id}_{file_id}.png")), (pred * 255).astype(np.uint8))
            overlay = create_overlay(item["image"], pred)
            cv2.imwrite(str(Path(CFG.RESULTS_DIR, "04_predictions/overlays", f"{experiment_name}_fold{fold_id}_{file_id}.png")), overlay)
            fig, ax = plt.subplots(1, 5, figsize=(18, 4))
            panels = [item["image"], item["gt"], item["prob"], pred, item["image"]]
            titles = ["MRI", "GT", "Probability", "Post mask", "Overlay"]
            for a, im, t in zip(ax, panels, titles):
                a.imshow(im, cmap="gray")
                a.set_title(t)
                a.axis("off")
            ax[-1].imshow(pred, alpha=0.35)
            plt.tight_layout()
            plt.savefig(Path(CFG.RESULTS_DIR, "04_predictions/comparisons", f"{experiment_name}_fold{fold_id}_{file_id}.png"), dpi=220)
            plt.close()

    df = pd.DataFrame(rows)
    df.to_csv(Path(CFG.RESULTS_DIR, "05_metrics", f"per_image_metrics_{safe_name(experiment_name)}_fold{fold_id}.csv"), index=False)

    clean = df.replace([np.inf, -np.inf], np.nan)
    avg = clean[METRIC_COLS].agg(["mean", "std"]).T.reset_index()
    avg.columns = ["metric", "mean", "std"]
    avg["fold"] = fold_id
    avg["experiment"] = experiment_name
    avg.to_csv(Path(CFG.RESULTS_DIR, "05_metrics/foldwise", f"average_metrics_{safe_name(experiment_name)}_fold{fold_id}.csv"), index=False)

    classwise = clean.groupby(["label", "label_name"])[METRIC_COLS].agg(["mean", "std"])
    classwise.columns = ["_".join(c).strip() for c in classwise.columns]
    classwise = classwise.reset_index()
    classwise["fold"] = fold_id
    classwise["experiment"] = experiment_name
    classwise.to_csv(Path(CFG.RESULTS_DIR, "05_metrics/classwise", f"classwise_{safe_name(experiment_name)}_fold{fold_id}.csv"), index=False)

    save_best_worst_cases(df, experiment_name, fold_id)
    return df, avg, classwise


def create_overlay(img, mask):
    rgb = cv2.cvtColor(normalize_to_u8(img), cv2.COLOR_GRAY2BGR)
    rgb[mask > 0.5] = [0, 0, 255]
    return rgb


def save_best_worst_cases(metrics_df, experiment_name, fold_id):
    clean = metrics_df.replace([np.inf, -np.inf], np.nan).copy()
    for kind, subdf in [
        ("best_cases", clean.sort_values("dice", ascending=False).head(10)),
        ("worst_cases", clean.sort_values("dice", ascending=True).head(10)),
    ]:
        out_dir = Path(CFG.RESULTS_DIR, "04_predictions", kind)
        out_dir.mkdir(parents=True, exist_ok=True)
        subdf.to_csv(out_dir / f"{safe_name(experiment_name)}_fold{fold_id}_{kind}.csv", index=False)
        for _, r in subdf.iterrows():
            src = Path(CFG.RESULTS_DIR, "04_predictions/comparisons", f"{experiment_name}_fold{fold_id}_{r['file_id']}.png")
            if src.exists():
                shutil.copy(src, out_dir / src.name)


# ============================================================
# Preprocessing search
# ============================================================

def search_preprocessing(df, fold_ids):
    candidates = generate_preprocess_candidates()
    print(f"Preprocessing candidates: {len(candidates)}")
    all_rows = []
    saved_figs = 0

    for cand_idx, cand in enumerate(candidates):
        exp_name = f"presearch_{cand_idx:03d}"
        fold_metrics = []
        print("\n" + "=" * 90)
        print(f"Testing preprocessing candidate {cand_idx+1}/{len(candidates)}")
        print(cand.name())
        print("=" * 90)

        # Save example preprocessing figure from first image.
        if CFG.SAVE_VISUAL_EXAMPLES and saved_figs < CFG.SAVE_FIRST_N_PREPROCESS_FIGURES:
            try:
                row0 = df.iloc[0]
                s0 = load_cheng_mat(row0["mat_path"])
                fig_path = Path(CFG.RESULTS_DIR, "01_preprocessing_search/candidate_examples", f"candidate_{cand_idx:03d}.png")
                preprocess_image(s0["image"], s0["tumor_mask"], cand, save_path=fig_path)
                saved_figs += 1
            except Exception as e:
                print(f"Could not save preprocessing figure: {e}")

        for fold in fold_ids:
            tr, val, _ = get_fold_data(df, fold)
            model, logs, _ = train_baseline(tr, val, cand, CFG.SEARCH_EPOCHS, fold, exp_name)
            _, val_avg = validate_model(
                model,
                create_dataloader(BrainTumorDataset(val, cand, CFG.USE_SOFT_FCM, augment=False), CFG.BATCH_SIZE, shuffle=False),
                get_loss(CFG.SEARCH_LOSS_NAME)
            )
            fold_metrics.append(val_avg)
            row = {
                "candidate_index": cand_idx,
                "fold": fold,
                "candidate_name": cand.name(),
                **asdict(cand),
                **{f"val_{k}": v for k, v in val_avg.items()},
            }
            all_rows.append(row)

    results = pd.DataFrame(all_rows)
    results.to_csv(Path(CFG.RESULTS_DIR, "01_preprocessing_search/preprocessing_search_results_raw.csv"), index=False)

    # aggregate across folds
    metric_cols = [c for c in results.columns if c.startswith("val_")]
    agg = results.groupby(["candidate_index", "candidate_name", "norm", "bias", "denoise", "contrast", "edge_enhance", "frequency", "tumor_guidance"])[metric_cols].mean().reset_index()
    agg = agg.sort_values("val_composite_score", ascending=False).reset_index(drop=True)
    agg.to_csv(Path(CFG.RESULTS_DIR, "01_preprocessing_search/preprocessing_search_results.csv"), index=False)

    best_row = agg.iloc[0]
    best_cand = PreprocessCandidate(
        norm=best_row["norm"], bias=best_row["bias"], denoise=best_row["denoise"],
        contrast=best_row["contrast"], edge_enhance=best_row["edge_enhance"],
        frequency=best_row["frequency"], tumor_guidance=best_row["tumor_guidance"]
    )
    pd.DataFrame([best_row]).to_csv(Path(CFG.RESULTS_DIR, "01_preprocessing_search/best_preprocessing_pipeline.csv"), index=False)
    print("\nBEST PREPROCESSING PIPELINE")
    print(best_cand)
    return best_cand, agg, results


# ============================================================
# Final pipeline using best preprocessing + best postprocessing
# ============================================================

def run_final_pipeline(df, fold_ids, best_pre):
    all_test_metrics = []
    all_post_rows = []

    for fold in fold_ids:
        print("\n" + "#" * 90)
        print(f"FINAL TRAINING FOLD {fold}")
        print("#" * 90)
        tr, val, test = get_fold_data(df, fold)
        exp_name = "final_basic_unet_bce_softfcm_bestpre"
        model, logs, model_path = train_baseline(tr, val, best_pre, CFG.FINAL_EPOCHS, fold, exp_name)

        val_probs = collect_probabilities(model, val, best_pre, fold, "val")
        best_post, post_df = search_postprocessing(val_probs, fold, exp_name)
        all_post_rows.append(post_df)
        print("BEST POSTPROCESSING:", best_post)

        test_probs = collect_probabilities(model, test, best_pre, fold, "test", max_save=CFG.SAVE_FIRST_N_PREDICTIONS)
        metrics_df, avg_df, classwise_df = evaluate_probability_items(test_probs, best_post, fold, exp_name, save_examples=True)
        all_test_metrics.append(metrics_df)

    all_metrics = pd.concat(all_test_metrics, ignore_index=True)
    all_metrics.to_csv(Path(CFG.RESULTS_DIR, "05_metrics/final_all_folds_per_image_metrics.csv"), index=False)

    all_post = pd.concat(all_post_rows, ignore_index=True)
    all_post.to_csv(Path(CFG.RESULTS_DIR, "03_postprocessing_search/postprocessing_search_results_all_folds.csv"), index=False)

    create_five_fold_summary(all_metrics)
    create_classwise_final_summary(all_metrics)
    create_final_plots(all_metrics, all_post)
    return all_metrics


def create_five_fold_summary(metrics_df):
    clean = metrics_df.replace([np.inf, -np.inf], np.nan)
    fold_summary = clean.groupby("fold")[METRIC_COLS].mean().reset_index()
    fold_summary.to_csv(Path(CFG.RESULTS_DIR, "05_metrics/foldwise/five_fold_per_fold_summary.csv"), index=False)

    rows = []
    for m in METRIC_COLS:
        rows.append({
            "metric": m,
            "mean": clean[m].mean(),
            "std": clean[m].std(),
            "mean_plus_minus_std": f"{clean[m].mean():.4f} ± {clean[m].std():.4f}",
        })
    final = pd.DataFrame(rows)
    final.to_csv(Path(CFG.RESULTS_DIR, "05_metrics/foldwise/five_fold_summary.csv"), index=False)
    return final


def create_classwise_final_summary(metrics_df):
    clean = metrics_df.replace([np.inf, -np.inf], np.nan)
    classwise = clean.groupby(["label", "label_name"])[METRIC_COLS].agg(["mean", "std"])
    classwise.columns = ["_".join(c).strip() for c in classwise.columns]
    classwise = classwise.reset_index()
    classwise.to_csv(Path(CFG.RESULTS_DIR, "05_metrics/classwise/final_classwise_summary.csv"), index=False)
    return classwise


def create_final_plots(metrics_df, post_df):
    clean = metrics_df.replace([np.inf, -np.inf], np.nan)

    # Metric boxplot
    plt.figure(figsize=(12, 6))
    data = [clean[m].dropna().values for m in ["dice", "iou", "boundary_f1", "precision", "sensitivity"]]
    plt.boxplot(data, labels=["Dice", "IoU", "BF1", "Precision", "Sensitivity"])
    plt.ylabel("Score")
    plt.title("Final segmentation metric distribution")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(Path(CFG.RESULTS_DIR, "06_figures/final_metric_boxplot.png"), dpi=300)
    plt.close()

    # Class-wise Dice
    plt.figure(figsize=(8, 5))
    clean.boxplot(column="dice", by="label_name")
    plt.title("Class-wise Dice distribution")
    plt.suptitle("")
    plt.xlabel("Tumor class")
    plt.ylabel("Dice")
    plt.tight_layout()
    plt.savefig(Path(CFG.RESULTS_DIR, "06_figures/classwise_dice_boxplot.png"), dpi=300)
    plt.close()

    # Postprocess threshold vs score for best-ish rows
    if "threshold" in post_df.columns:
        plt.figure(figsize=(10, 5))
        tmp = post_df.groupby("threshold")["composite_score"].mean().reset_index()
        plt.plot(tmp["threshold"], tmp["composite_score"], marker="o")
        plt.xlabel("Threshold")
        plt.ylabel("Composite score")
        plt.title("Post-processing threshold effect")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(Path(CFG.RESULTS_DIR, "06_figures/postprocess_threshold_effect.png"), dpi=300)
        plt.close()


# ============================================================
# Summary report
# ============================================================

def generate_final_report(best_pre, final_metrics=None):
    pre_path = Path(CFG.RESULTS_DIR, "01_preprocessing_search/best_preprocessing_pipeline.csv")
    post_path = Path(CFG.RESULTS_DIR, "03_postprocessing_search/postprocessing_search_results_all_folds.csv")
    five_path = Path(CFG.RESULTS_DIR, "05_metrics/foldwise/five_fold_summary.csv")
    class_path = Path(CFG.RESULTS_DIR, "05_metrics/classwise/final_classwise_summary.csv")

    text = []
    text.append("Q1-Level Brain Tumor Segmentation Pre/Post Processing Search Summary")
    text.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    text.append("")
    text.append(f"Dataset root: {CFG.DATASET_ROOT}")
    text.append(f"Results root: {CFG.RESULTS_DIR}")
    text.append("")
    text.append("Fixed fair baseline model:")
    text.append("Basic U-Net + BCE + MRI + Soft FCM guidance")
    text.append("")
    text.append("Best preprocessing pipeline:")
    text.append(str(best_pre))
    text.append("")

    if pre_path.exists():
        text.append("Top preprocessing rows:")
        text.append(pd.read_csv(pre_path).to_string(index=False))
        text.append("")

    if post_path.exists():
        text.append("Top post-processing rows:")
        text.append(pd.read_csv(post_path).sort_values("composite_score", ascending=False).head(10).to_string(index=False))
        text.append("")

    if five_path.exists():
        text.append("Five-fold final summary:")
        text.append(pd.read_csv(five_path).to_string(index=False))
        text.append("")

    if class_path.exists():
        text.append("Class-wise final summary:")
        text.append(pd.read_csv(class_path).to_string(index=False))
        text.append("")

    text.append("Important interpretation:")
    text.append("This script isolates preprocessing and post-processing. After this, keep the best pre/post fixed when comparing architectures.")
    text.append("Next stage: compare Basic U-Net, Residual U-Net, Attention U-Net, UNet++, DeepLabV3+, and your proposed hybrid model under the same pre/post settings.")

    out = "\n".join(text)
    with open(Path(CFG.RESULTS_DIR, "07_final_summary/final_report_summary.txt"), "w", encoding="utf-8") as f:
        f.write(out)
    print(out)


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 90)
    print("Q1-LEVEL PREPROCESSING + POST-PROCESSING SEARCH PIPELINE")
    print("=" * 90)
    set_seed(CFG.SEED)
    make_dirs()
    print_gpu_info()

    print("\n[1] Building dataset table")
    df = build_dataset_table()

    print("\n[2] Loading / creating fold mapping")
    df_cv = try_load_cvind(df)
    df = df_cv.copy() if df_cv is not None else create_patientwise_folds(df, CFG.NUM_FOLDS)
    fold_ids = list(range(1, CFG.NUM_FOLDS + 1)) if CFG.RUN_FULL_5_FOLD else [1]
    print(f"Running folds: {fold_ids}")

    print("\n[3] Searching best preprocessing pipeline")
    best_pre, pre_agg, pre_raw = search_preprocessing(df, fold_ids)

    print("\n[4] Training final model and searching best post-processing pipeline")
    final_metrics = run_final_pipeline(df, fold_ids, best_pre)

    print("\n[5] Generating final report")
    generate_final_report(best_pre, final_metrics)

    print("\nDONE ✅")
    print(f"All outputs saved to: {CFG.RESULTS_DIR}")


if __name__ == "__main__":
    main()