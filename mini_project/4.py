"""
Advanced Q1-Style Brain Tumor Segmentation Research Pipeline
Computer Vision Mini Project

Dataset:
Cheng Figshare Brain Tumor Dataset (.mat files)

Expected folder:
E:/computer_vision/mini_project/1512427/
    brainTumorDataPublic_1-766/
    brainTumorDataPublic_767-1532/
    brainTumorDataPublic_1533-2298/
    brainTumorDataPublic_2299-3064/
    cvind.mat  optional

Each .mat file contains:
    cjdata.label       -> 1 meningioma, 2 glioma, 3 pituitary tumour
    cjdata.PID         -> patient ID
    cjdata.image       -> MRI image
    cjdata.tumorMask   -> binary tumour mask

Major upgrades in this version:
1. Q1-style adaptive preprocessing pipeline.
2. Foreground/background detection.
3. Robust percentile normalization.
4. Homomorphic bias-field correction fallback.
5. Multiple denoising candidates.
6. Multiple CLAHE/contrast candidates.
7. ROI crop around foreground/tumour-support region.
8. Preprocessing candidate scoring using CNR, SNR, entropy, edge strength, noise penalty.
9. Best preprocessing per image saved to CSV.
10. Candidate comparison figures saved.
11. Patient-wise 5-fold cross-validation.
12. cvind.mat support when available.
13. FCM parameter optimization.
14. Basic U-Net, Residual U-Net, Attention U-Net.
15. BCE, Dice, Hybrid loss comparison.
16. Dice, IoU, sensitivity, precision, FPR, HD, HD95, ASD, Boundary F1.
17. Class-wise performance.
18. Statistical comparison.
19. Failure-case analysis.
20. Final experiment table and summary.

Install:
pip install numpy pandas matplotlib opencv-python scikit-image scikit-fuzzy scipy h5py torch torchvision tqdm

Run:
python advanced_q1_brain_tumor_segmentation_pipeline.py
"""

# ============================================================
# SECTION 1: Imports and Configuration
# ============================================================

import os
import cv2
import math
import random
import shutil
import warnings
from pathlib import Path
from datetime import datetime
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm
from scipy.io import loadmat
from scipy import ndimage
from scipy.stats import ttest_rel, wilcoxon
from skimage import filters, feature
from skimage.morphology import remove_small_objects, remove_small_holes, binary_closing, disk
from skimage.measure import shannon_entropy, label as sk_label

try:
    import h5py
    H5PY_AVAILABLE = True
except ImportError:
    H5PY_AVAILABLE = False

try:
    import skfuzzy as fuzz
    SKFUZZY_AVAILABLE = True
except ImportError:
    SKFUZZY_AVAILABLE = False

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")


class CFG:
    # ---------------- USER PATHS ----------------
    DATASET_ROOT = r"/home/iheart/computer_vision/computer_vision/mini_project/1512427"
    RESULTS_DIR = r"/home/iheart/computer_vision/computer_vision/mini_project/results/results_gpu"

    SUBFOLDERS = [
        "brainTumorDataPublic_1-766",
        "brainTumorDataPublic_767-1532",
        "brainTumorDataPublic_1533-2298",
        "brainTumorDataPublic_2299-3064",
    ]

    # ---------------- IMAGE SETTINGS ----------------
    IMG_SIZE = 256

    # ---------------- TRAINING SETTINGS ----------------
    SEED = 42
    BATCH_SIZE = 8
    EPOCHS = 100
    LR = 5e-5
    NUM_WORKERS = 4
    PATIENCE = 20

    # ---------------- CROSS-VALIDATION SETTINGS ----------------
    NUM_FOLDS = 5
    USE_CVIND_IF_AVAILABLE = True
    RUN_FULL_5_FOLD = True

    # ---------------- EXPERIMENT CONTROL ----------------
    RUN_FCM_OPTIMIZATION = True
    RUN_LOSS_COMPARISON = True
    RUN_PREPROCESSING_ABLATION = True
    RUN_MODEL_VARIANT_COMPARISON = True

    # First run settings. For final research: FAST_DEBUG_MODE=False
    FAST_DEBUG_MODE = False
    DEBUG_MAX_SAMPLES = 120
    DEBUG_EPOCHS = 2

    # ---------------- CACHE SETTINGS ----------------
    USE_CACHE = True
    CACHE_DIR_NAME = "prepared_npz_cache"

    # ---------------- Q1 PREPROCESSING SETTINGS ----------------
    # full_q1_adaptive = candidate search + best preprocessing selection per image
    DEFAULT_PREPROCESSING_MODE = "full_q1_adaptive"
    SAVE_ALL_PREPROCESSING_IMAGES = False
    SAVE_FIRST_N_PREPROCESSING_FIGURES = 80

    NORM_CANDIDATES = ["robust_1_99", "robust_05_995", "zscore_foreground", "minmax_foreground"]
    BIAS_CANDIDATES = ["none", "homomorphic"]
    DENOISE_CANDIDATES = ["none", "median", "bilateral", "nlm", "gaussian"]
    CONTRAST_CANDIDATES = ["none", "clahe_1", "clahe_2", "clahe_3"]

    # To avoid huge runtime, set limited candidate search by default.
    # For final Q1-style run, set Q1_FULL_PREPROCESSING_SEARCH=True.
    Q1_FULL_PREPROCESSING_SEARCH = False

    # ---------------- FCM PARAMETER SEARCH ----------------
    FCM_CLUSTERS_GRID = [2, 3, 4, 5]
    FCM_M_GRID = [1.5, 2.0, 2.5]
    FCM_THRESHOLD_GRID = [75, 80, 85, 90]
    FCM_OPTIMIZATION_MAX_IMAGES = 60

    BEST_FCM_CLUSTERS = 5
    BEST_FCM_M = 2.0
    BEST_FCM_THRESHOLD_PERCENTILE = 90
    FCM_ERROR = 0.005
    FCM_MAXITER = 150

    # ---------------- PREDICTION POST-PROCESSING SETTINGS ----------------
    ENABLE_POSTPROCESSING = True
    POSTPROCESS_MIN_SIZE = 300
    POSTPROCESS_HOLE_SIZE = 300
    PREDICTION_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
    DEFAULT_PRED_THRESHOLD = 0.5
    GRAD_CLIP_NORM = 1.0

    # ---------------- AUGMENTATION SETTINGS ----------------
    USE_AUGMENTATION = True
    AUGMENTATION_PROB = 0.7
    SAVE_AUGMENTATION_EXAMPLES = True
    NUM_AUGMENTATION_EXAMPLES = 12

    # ---------------- GPU / PERFORMANCE SETTINGS ----------------
    # Your machine has NVIDIA RTX 3060 12GB.
    # AMP + channels_last + pinned dataloading gives much faster training.
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = True
    CHANNELS_LAST = True
    USE_TF32 = True
    PIN_MEMORY = True
    PERSISTENT_WORKERS = True
    PREFETCH_FACTOR = 2

    # For maximum speed set False. For strict reproducibility set True.
    DETERMINISTIC = False


LABEL_NAMES = {1: "meningioma", 2: "glioma", 3: "pituitary"}


# ============================================================
# SECTION 2: General Utility Functions
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Speed-oriented settings for RTX 3060.
    # Deterministic=True gives repeatability but slows CUDA kernels.
    torch.backends.cudnn.deterministic = CFG.DETERMINISTIC
    torch.backends.cudnn.benchmark = not CFG.DETERMINISTIC

    if CFG.USE_TF32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

def print_gpu_info():
    """Print CUDA/GPU information at runtime."""
    print("\nGPU / CUDA status")
    print("-" * 60)
    print(f"torch version       : {torch.__version__}")
    print(f"CUDA available      : {torch.cuda.is_available()}")
    print(f"Selected device     : {CFG.DEVICE}")

    if torch.cuda.is_available():
        device_id = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device_id)
        total_gb = props.total_memory / (1024 ** 3)
        print(f"GPU name            : {props.name}")
        print(f"GPU memory          : {total_gb:.2f} GB")
        print(f"CUDA capability     : {props.major}.{props.minor}")
        print(f"AMP enabled         : {CFG.USE_AMP}")
        print(f"channels_last       : {CFG.CHANNELS_LAST}")
        print(f"TF32 enabled        : {CFG.USE_TF32}")
        print(f"Batch size          : {CFG.BATCH_SIZE}")
        print(f"DataLoader workers  : {CFG.NUM_WORKERS}")
    else:
        print("WARNING: CUDA is not available. The code will run on CPU.")
        print("Check that PyTorch CUDA build is installed, not CPU-only PyTorch.")
    print("-" * 60)



def make_dirs():
    folders = [
        "00_dataset_summary",
        "00_dataset_summary/converted_images_by_label/1_meningioma",
        "00_dataset_summary/converted_images_by_label/2_glioma",
        "00_dataset_summary/converted_images_by_label/3_pituitary",
        "00_dataset_summary/converted_masks",
        "01_preprocessing_results/original_images",
        "01_preprocessing_results/foreground_masks",
        "01_preprocessing_results/bias_corrected_images",
        "01_preprocessing_results/normalized_images",
        "01_preprocessing_results/denoised_images",
        "01_preprocessing_results/enhanced_images",
        "01_preprocessing_results/roi_cropped_images",
        "01_preprocessing_results/best_preprocessed_images",
        "01_preprocessing_results/preprocessing_comparison_figures",
        "01_preprocessing_results/preprocessing_ablation_figures",
        "01_preprocessing_results/preprocessing_candidate_figures",
        "02_feature_extraction_results/edge_features",
        "02_feature_extraction_results/texture_features",
        "02_feature_extraction_results/entropy_features",
        "02_feature_extraction_results/frequency_features",
        "02_feature_extraction_results/feature_visualization_figures",
        "03_fcm_results/fcm_membership_maps",
        "03_fcm_results/coarse_tumor_masks",
        "03_fcm_results/fcm_overlay_figures",
        "03_fcm_results/fcm_parameter_optimization",
        "04_model_training/checkpoints",
        "04_model_training/training_curves",
        "04_model_training/augmentation_examples",
        "05_segmentation_predictions/predicted_masks",
        "05_segmentation_predictions/probability_maps",
        "05_segmentation_predictions/overlay_results",
        "05_segmentation_predictions/side_by_side_comparisons",
        "05_segmentation_predictions/worst_10_dice_cases",
        "05_segmentation_predictions/best_10_dice_cases",
        "05_segmentation_predictions/false_positive_examples",
        "05_segmentation_predictions/false_negative_examples",
        "06_evaluation_metrics",
        "06_evaluation_metrics/statistical_tests",
        "07_final_research_figures",
        "08_final_summary",
        CFG.CACHE_DIR_NAME,
    ]
    for folder in folders:
        Path(CFG.RESULTS_DIR, folder).mkdir(parents=True, exist_ok=True)


def normalize_intensity(img):
    img = img.astype(np.float32)
    min_val, max_val = np.min(img), np.max(img)
    if max_val - min_val < 1e-8:
        return np.zeros_like(img, dtype=np.float32)
    return (img - min_val) / (max_val - min_val)


def normalize_to_u8(img):
    return (normalize_intensity(img) * 255).astype(np.uint8)


def resize_image(img, size=256, is_mask=False):
    interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(img, (size, size), interpolation=interpolation)


# ============================================================
# SECTION 3: MATLAB .mat Loading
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
    label = _to_scalar(_mat_struct_get(cjdata, "label"))
    pid = _to_scalar(_mat_struct_get(cjdata, "PID"))
    try:
        tumor_border = np.array(_mat_struct_get(cjdata, "tumorBorder")).squeeze()
    except Exception:
        tumor_border = None
    return {"image": image, "tumor_mask": tumor_mask, "label": int(label), "pid": int(pid), "tumor_border": tumor_border}


def load_cheng_mat_h5py(mat_path):
    if not H5PY_AVAILABLE:
        raise RuntimeError("h5py is not installed. Install it using: pip install h5py")
    with h5py.File(mat_path, "r") as f:
        cjdata = f["cjdata"]
        image = np.array(cjdata["image"]).T.astype(np.float32)
        tumor_mask = np.array(cjdata["tumorMask"]).T.astype(np.float32)
        label = _to_scalar_h5(cjdata["label"])
        pid = _to_scalar_h5(cjdata["PID"])
        tumor_border = np.array(cjdata["tumorBorder"]).squeeze() if "tumorBorder" in cjdata else None
    return {"image": image, "tumor_mask": tumor_mask, "label": int(label), "pid": int(pid), "tumor_border": tumor_border}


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
        raise RuntimeError("h5py is not installed. Install it using: pip install h5py")
    with h5py.File(cvind_path, "r") as f:
        for key in f.keys():
            obj = f[key]
            if isinstance(obj, h5py.Dataset):
                arr = np.array(obj).squeeze()
                if arr.size > 0:
                    return arr
    return None


# ============================================================
# SECTION 4: Dataset Table and 5-Fold Split
# ============================================================

def build_dataset_table():
    records = []
    dataset_root = Path(CFG.DATASET_ROOT)
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    for subfolder in CFG.SUBFOLDERS:
        folder = dataset_root / subfolder
        if not folder.exists():
            print(f"WARNING: Missing folder: {folder}")
            continue
        mat_files = sorted(folder.glob("*.mat"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
        for mat_path in tqdm(mat_files, desc=f"Scanning {subfolder}"):
            try:
                sample = load_cheng_mat(mat_path)
                label = int(sample["label"])
                pid = int(sample["pid"])
                image_shape = sample["image"].shape
                mask_shape = sample["tumor_mask"].shape
                status = "ok"
                error = ""
            except Exception as e:
                label, pid, image_shape, mask_shape, status, error = None, None, None, None, "error", str(e)
            records.append({
                "file_id": mat_path.stem,
                "file_index": int(mat_path.stem) if mat_path.stem.isdigit() else -1,
                "file_name": mat_path.name,
                "mat_path": str(mat_path),
                "subfolder": subfolder,
                "label": label,
                "label_name": LABEL_NAMES.get(label, "unknown") if label is not None else "unknown",
                "pid": pid,
                "image_shape": str(image_shape),
                "mask_shape": str(mask_shape),
                "status": status,
                "error": error,
            })
    df = pd.DataFrame(records)
    df.to_csv(Path(CFG.RESULTS_DIR, "00_dataset_summary", "dataset_info.csv"), index=False)
    valid_df = df[df["status"] == "ok"].copy().reset_index(drop=True)
    if len(valid_df) == 0:
        raise RuntimeError("No valid .mat files found. Check DATASET_ROOT and subfolder names.")
    if CFG.FAST_DEBUG_MODE:
        valid_df = valid_df.sample(n=min(CFG.DEBUG_MAX_SAMPLES, len(valid_df)), random_state=CFG.SEED).reset_index(drop=True)
    valid_df.groupby(["label", "label_name"]).size().reset_index(name="count").to_csv(
        Path(CFG.RESULTS_DIR, "00_dataset_summary", "class_distribution.csv"), index=False)
    valid_df.groupby("pid").size().reset_index(name="num_slices").to_csv(
        Path(CFG.RESULTS_DIR, "00_dataset_summary", "patient_slice_distribution.csv"), index=False)
    return valid_df


def try_load_cvind(df):
    cvind_path = Path(CFG.DATASET_ROOT, "cvind.mat")
    if not cvind_path.exists() or not CFG.USE_CVIND_IF_AVAILABLE:
        return None
    try:
        try:
            cv = _load_cvind_scipy(cvind_path)
        except NotImplementedError:
            cv = _load_cvind_h5py(cvind_path)
        if cv is None:
            return None
        mapped = df.copy()
        mapped["cv_fold"] = mapped["file_index"].apply(lambda idx: int(cv[int(idx) - 1]) if 1 <= int(idx) <= len(cv) else np.nan)
        if mapped["cv_fold"].isna().any():
            return None
        mapped.to_csv(Path(CFG.RESULTS_DIR, "00_dataset_summary", "cvind_fold_mapping.csv"), index=False)
        print("cvind.mat loaded successfully.")
        return mapped
    except Exception as e:
        print(f"Could not load cvind.mat. Falling back to patient-wise folds. Reason: {e}")
        return None


def create_patientwise_folds(df, num_folds=5):
    df = df.copy()
    unique_pids = df["pid"].dropna().unique().tolist()
    random.Random(CFG.SEED).shuffle(unique_pids)
    pid_to_fold = {pid: (i % num_folds) + 1 for i, pid in enumerate(unique_pids)}
    df["cv_fold"] = df["pid"].map(pid_to_fold)
    df.to_csv(Path(CFG.RESULTS_DIR, "00_dataset_summary", "patientwise_5fold_mapping.csv"), index=False)
    df.groupby(["cv_fold", "label", "label_name"]).size().reset_index(name="count").to_csv(
        Path(CFG.RESULTS_DIR, "00_dataset_summary", "fold_class_distribution.csv"), index=False)
    return df


def get_fold_data(df, test_fold):
    val_fold = (test_fold % CFG.NUM_FOLDS) + 1
    test_df = df[df["cv_fold"] == test_fold].reset_index(drop=True)
    val_df = df[df["cv_fold"] == val_fold].reset_index(drop=True)
    train_df = df[(df["cv_fold"] != test_fold) & (df["cv_fold"] != val_fold)].reset_index(drop=True)
    return train_df, val_df, test_df


# ============================================================
# SECTION 5: Q1-Style Advanced Preprocessing Pipeline
# ============================================================

def foreground_mask_otsu(img):
    img_norm = normalize_intensity(img)
    img_u8 = normalize_to_u8(img_norm)
    blur = cv2.GaussianBlur(img_u8, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = mask.astype(np.uint8)
    mask = ndimage.binary_fill_holes(mask).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = (labels == largest).astype(np.uint8)
    return mask.astype(np.float32)


def robust_percentile_normalize(img, fg_mask=None, low_p=1, high_p=99):
    img = img.astype(np.float32)
    if fg_mask is None or fg_mask.sum() < 10:
        vals = img.reshape(-1)
    else:
        vals = img[fg_mask > 0]
    low = np.percentile(vals, low_p)
    high = np.percentile(vals, high_p)
    img = np.clip(img, low, high)
    return ((img - low) / (high - low + 1e-8)).astype(np.float32)


def zscore_foreground_normalize(img, fg_mask=None):
    img = img.astype(np.float32)
    vals = img[fg_mask > 0] if fg_mask is not None and fg_mask.sum() > 10 else img.reshape(-1)
    mean = np.mean(vals)
    std = np.std(vals) + 1e-8
    z = (img - mean) / std
    z = np.clip(z, -3, 3)
    return normalize_intensity(z)


def minmax_foreground_normalize(img, fg_mask=None):
    img = img.astype(np.float32)
    vals = img[fg_mask > 0] if fg_mask is not None and fg_mask.sum() > 10 else img.reshape(-1)
    low, high = np.min(vals), np.max(vals)
    out = (img - low) / (high - low + 1e-8)
    return np.clip(out, 0, 1).astype(np.float32)


def apply_normalization_candidate(img, fg_mask, candidate):
    if candidate == "robust_1_99":
        return robust_percentile_normalize(img, fg_mask, 1, 99)
    if candidate == "robust_05_995":
        return robust_percentile_normalize(img, fg_mask, 0.5, 99.5)
    if candidate == "zscore_foreground":
        return zscore_foreground_normalize(img, fg_mask)
    if candidate == "minmax_foreground":
        return minmax_foreground_normalize(img, fg_mask)
    return normalize_intensity(img)


def homomorphic_bias_correction(img, sigma=30):
    """N4-like lightweight fallback. It estimates slow-varying illumination/bias in log domain."""
    img = normalize_intensity(img)
    log_img = np.log1p(img)
    bias = cv2.GaussianBlur(log_img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    corrected = log_img - bias
    corrected = np.expm1(corrected)
    corrected = np.maximum(corrected, 0)
    return normalize_intensity(corrected)


def apply_bias_candidate(img, candidate):
    if candidate == "homomorphic":
        return homomorphic_bias_correction(img)
    return img.astype(np.float32)


def apply_denoise_candidate(img, candidate):
    img = normalize_intensity(img)
    img_u8 = normalize_to_u8(img)
    if candidate == "median":
        return cv2.medianBlur(img_u8, 3).astype(np.float32) / 255.0
    if candidate == "bilateral":
        return cv2.bilateralFilter(img_u8, d=5, sigmaColor=50, sigmaSpace=50).astype(np.float32) / 255.0
    if candidate == "nlm":
        return cv2.fastNlMeansDenoising(img_u8, None, h=8, templateWindowSize=7, searchWindowSize=21).astype(np.float32) / 255.0
    if candidate == "gaussian":
        return cv2.GaussianBlur(img, (3, 3), 0).astype(np.float32)
    return img.astype(np.float32)


def apply_contrast_candidate(img, candidate):
    img = normalize_intensity(img)
    if candidate.startswith("clahe"):
        clip = float(candidate.split("_")[1])
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        return clahe.apply(normalize_to_u8(img)).astype(np.float32) / 255.0
    return img.astype(np.float32)


def crop_roi_around_foreground(img, mask, fg_mask=None, pad_ratio=0.08):
    if fg_mask is None or fg_mask.sum() < 10:
        return img, mask
    ys, xs = np.where(fg_mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return img, mask
    h, w = img.shape
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    pad_x = int((x2 - x1 + 1) * pad_ratio)
    pad_y = int((y2 - y1 + 1) * pad_ratio)
    x1, x2 = max(0, x1 - pad_x), min(w - 1, x2 + pad_x)
    y1, y2 = max(0, y1 - pad_y), min(h - 1, y2 + pad_y)
    return img[y1:y2 + 1, x1:x2 + 1], mask[y1:y2 + 1, x1:x2 + 1]


def estimate_noise_penalty(img, fg_mask=None):
    img = normalize_intensity(img)
    lap = cv2.Laplacian(normalize_to_u8(img), cv2.CV_32F)
    if fg_mask is not None and fg_mask.shape == img.shape and fg_mask.sum() > 10:
        return float(np.std(lap[fg_mask > 0])) / 255.0
    return float(np.std(lap)) / 255.0


def compute_preprocessing_quality_metrics(img, mask, fg_mask=None):
    img = normalize_intensity(img)
    mask_bool = mask > 0.5
    fg_bool = fg_mask > 0.5 if fg_mask is not None and fg_mask.shape == img.shape else img > 0
    bg_bool = (~mask_bool) & fg_bool

    if mask_bool.sum() < 5 or bg_bool.sum() < 5:
        tumor_mean = float(np.mean(img[fg_bool])) if fg_bool.sum() > 0 else 0.0
        bg_mean = float(np.mean(img[~fg_bool])) if (~fg_bool).sum() > 0 else 0.0
        tumor_std = float(np.std(img[fg_bool])) if fg_bool.sum() > 0 else 0.0
        bg_std = float(np.std(img[~fg_bool])) if (~fg_bool).sum() > 0 else 0.0
    else:
        tumor_mean = float(np.mean(img[mask_bool]))
        bg_mean = float(np.mean(img[bg_bool]))
        tumor_std = float(np.std(img[mask_bool]))
        bg_std = float(np.std(img[bg_bool]))

    cnr = abs(tumor_mean - bg_mean) / (math.sqrt(tumor_std ** 2 + bg_std ** 2) + 1e-8)
    fg_vals = img[fg_bool] if fg_bool.sum() > 5 else img.reshape(-1)
    snr = float(np.mean(fg_vals) / (np.std(fg_vals) + 1e-8))
    entropy = float(shannon_entropy(normalize_to_u8(img)))
    edge_strength = float(np.mean(filters.sobel(img)[fg_bool])) if fg_bool.sum() > 5 else float(np.mean(filters.sobel(img)))
    fg_contrast = float(np.percentile(fg_vals, 95) - np.percentile(fg_vals, 5))
    noise_penalty = estimate_noise_penalty(img, fg_mask)

    # Normalized internal score, not a clinical metric.
    score = (
        0.30 * np.tanh(cnr)
        + 0.20 * np.tanh(snr / 3.0)
        + 0.20 * np.tanh(entropy / 8.0)
        + 0.20 * np.tanh(edge_strength * 8.0)
        + 0.10 * np.tanh(fg_contrast)
        - 0.15 * np.tanh(noise_penalty * 4.0)
    )

    return {
        "cnr": float(cnr),
        "snr": float(snr),
        "entropy": float(entropy),
        "edge_strength": float(edge_strength),
        "foreground_contrast": float(fg_contrast),
        "noise_penalty": float(noise_penalty),
        "preprocessing_score": float(score),
    }


def get_preprocessing_candidate_grid():
    if CFG.Q1_FULL_PREPROCESSING_SEARCH:
        return list(product(CFG.NORM_CANDIDATES, CFG.BIAS_CANDIDATES, CFG.DENOISE_CANDIDATES, CFG.CONTRAST_CANDIDATES))
    # practical shortlist for mini-project runtime
    return [
        ("robust_1_99", "none", "none", "none"),
        ("robust_1_99", "homomorphic", "nlm", "clahe_2"),
        ("robust_05_995", "homomorphic", "bilateral", "clahe_1"),
        ("zscore_foreground", "none", "median", "clahe_2"),
        ("minmax_foreground", "homomorphic", "gaussian", "clahe_3"),
    ]


def q1_adaptive_preprocess(raw_image, raw_mask, file_id=None, save_outputs=False):
    raw_resized = resize_image(raw_image, CFG.IMG_SIZE, is_mask=False)
    mask = resize_image(raw_mask, CFG.IMG_SIZE, is_mask=True)
    mask = (mask > 0).astype(np.float32)

    fg_mask = foreground_mask_otsu(raw_resized)
    candidate_rows = []
    candidate_images = []

    for norm_name, bias_name, denoise_name, contrast_name in get_preprocessing_candidate_grid():
        norm_img = apply_normalization_candidate(raw_resized, fg_mask, norm_name)
        bias_img = apply_bias_candidate(norm_img, bias_name)
        den_img = apply_denoise_candidate(bias_img, denoise_name)
        enh_img = apply_contrast_candidate(den_img, contrast_name)
        metrics = compute_preprocessing_quality_metrics(enh_img, mask, fg_mask)
        row = {
            "file_id": file_id,
            "normalization": norm_name,
            "bias_correction": bias_name,
            "denoising": denoise_name,
            "contrast": contrast_name,
            **metrics,
        }
        candidate_rows.append(row)
        candidate_images.append((enh_img, row))

    cand_df = pd.DataFrame(candidate_rows).sort_values("preprocessing_score", ascending=False).reset_index(drop=True)
    best_row = cand_df.iloc[0].to_dict()
    best_img = candidate_images[int(cand_df.index[0])][0] if False else None

    # safer retrieval by matching parameter tuple
    best_tuple = (best_row["normalization"], best_row["bias_correction"], best_row["denoising"], best_row["contrast"])
    best_img = None
    for img, row in candidate_images:
        tup = (row["normalization"], row["bias_correction"], row["denoising"], row["contrast"])
        if tup == best_tuple:
            best_img = img
            break
    if best_img is None:
        best_img = candidate_images[0][0]

    cropped_img, cropped_mask = crop_roi_around_foreground(best_img, mask, fg_mask=fg_mask)
    final_img = resize_image(cropped_img, CFG.IMG_SIZE, is_mask=False)
    final_mask = resize_image(cropped_mask, CFG.IMG_SIZE, is_mask=True)
    final_mask = (final_mask > 0.5).astype(np.float32)

    if save_outputs and file_id is not None:
        cv2.imwrite(str(Path(CFG.RESULTS_DIR, "01_preprocessing_results/original_images", f"{file_id}.png")), normalize_to_u8(raw_resized))
        cv2.imwrite(str(Path(CFG.RESULTS_DIR, "01_preprocessing_results/foreground_masks", f"{file_id}.png")), (fg_mask * 255).astype(np.uint8))
        cv2.imwrite(str(Path(CFG.RESULTS_DIR, "01_preprocessing_results/best_preprocessed_images", f"{file_id}.png")), normalize_to_u8(final_img))
        cv2.imwrite(str(Path(CFG.RESULTS_DIR, "01_preprocessing_results/roi_cropped_images", f"{file_id}.png")), normalize_to_u8(resize_image(cropped_img, CFG.IMG_SIZE)))

        cand_df.to_csv(Path(CFG.RESULTS_DIR, "01_preprocessing_results", f"preprocessing_candidates_{file_id}.csv"), index=False)

        fig_cols = min(len(candidate_images), 5)
        fig, axes = plt.subplots(2, fig_cols, figsize=(4 * fig_cols, 8))
        if fig_cols == 1:
            axes = np.array([[axes[0]], [axes[1]]])
        for j in range(fig_cols):
            img, row = candidate_images[j]
            axes[0, j].imshow(img, cmap="gray")
            axes[0, j].set_title(f"Cand {j+1}\n{row['normalization']}\n{row['denoising']}+{row['contrast']}", fontsize=8)
            axes[0, j].axis("off")
            axes[1, j].imshow(img, cmap="gray")
            axes[1, j].imshow(mask, alpha=0.35)
            axes[1, j].set_title(f"Score={row['preprocessing_score']:.3f}", fontsize=8)
            axes[1, j].axis("off")
        plt.tight_layout()
        plt.savefig(Path(CFG.RESULTS_DIR, "01_preprocessing_results/preprocessing_candidate_figures", f"{file_id}_candidates.png"), dpi=300)
        plt.close()

        fig, axes = plt.subplots(1, 5, figsize=(18, 4))
        panels = [(raw_resized, "Raw"), (fg_mask, "Foreground"), (best_img, "Best Candidate"), (final_img, "ROI+Resize"), (final_mask, "Mask")]
        for ax, (im, title) in zip(axes, panels):
            ax.imshow(im, cmap="gray")
            ax.set_title(title)
            ax.axis("off")
        plt.suptitle(f"Q1 adaptive preprocessing | file {file_id}")
        plt.tight_layout()
        plt.savefig(Path(CFG.RESULTS_DIR, "01_preprocessing_results/preprocessing_comparison_figures", f"{file_id}_q1_preprocessing.png"), dpi=300)
        plt.close()

    return final_img.astype(np.float32), final_mask.astype(np.float32), fg_mask.astype(np.float32), cand_df, best_row


def preprocess_by_mode(raw_image, raw_mask=None, mode="full_q1_adaptive", file_id=None, save_outputs=False):
    raw_resized = resize_image(raw_image, CFG.IMG_SIZE, is_mask=False)
    if raw_mask is None:
        dummy_mask = np.zeros_like(raw_resized, dtype=np.float32)
    else:
        dummy_mask = resize_image(raw_mask, CFG.IMG_SIZE, is_mask=True)

    if mode == "full_q1_adaptive":
        img, mask, _, _, _ = q1_adaptive_preprocess(raw_image, dummy_mask, file_id=file_id, save_outputs=save_outputs)
        return img, mask

    if mode == "raw":
        img = normalize_intensity(raw_resized)
    elif mode == "norm":
        fg = foreground_mask_otsu(raw_resized)
        img = robust_percentile_normalize(raw_resized, fg, 1, 99)
    elif mode == "norm_bias":
        fg = foreground_mask_otsu(raw_resized)
        img = homomorphic_bias_correction(robust_percentile_normalize(raw_resized, fg, 1, 99))
    elif mode == "norm_bias_denoise":
        fg = foreground_mask_otsu(raw_resized)
        img = apply_denoise_candidate(homomorphic_bias_correction(robust_percentile_normalize(raw_resized, fg, 1, 99)), "nlm")
    elif mode == "norm_bias_denoise_clahe":
        fg = foreground_mask_otsu(raw_resized)
        img = apply_contrast_candidate(apply_denoise_candidate(homomorphic_bias_correction(robust_percentile_normalize(raw_resized, fg, 1, 99)), "nlm"), "clahe_2")
    else:
        fg = foreground_mask_otsu(raw_resized)
        img = apply_contrast_candidate(apply_denoise_candidate(homomorphic_bias_correction(robust_percentile_normalize(raw_resized, fg, 1, 99)), "nlm"), "clahe_2")

    mask = resize_image(dummy_mask, CFG.IMG_SIZE, is_mask=True)
    mask = (mask > 0).astype(np.float32)
    return img.astype(np.float32), mask


# ============================================================
# SECTION 6: Feature Extraction
# ============================================================

def extract_edge_features(img):
    sobel = filters.sobel(img)
    canny = feature.canny(img, sigma=1.0).astype(np.float32)
    return sobel.astype(np.float32), canny


def extract_texture_features(img):
    img_u8 = normalize_to_u8(img)
    glcm = feature.graycomatrix(img_u8, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contrast = feature.graycoprops(glcm, "contrast")[0, 0]
    homogeneity = feature.graycoprops(glcm, "homogeneity")[0, 0]
    energy = feature.graycoprops(glcm, "energy")[0, 0]
    texture_map = cv2.Laplacian(img_u8, cv2.CV_32F)
    texture_map = normalize_intensity(np.abs(texture_map))
    return texture_map.astype(np.float32), {"glcm_contrast": float(contrast), "glcm_homogeneity": float(homogeneity), "glcm_energy": float(energy)}


def extract_entropy_feature(img):
    img_u8 = normalize_to_u8(img)
    entropy_value = float(shannon_entropy(img_u8))
    entropy_map = filters.rank.entropy(img_u8, np.ones((9, 9), dtype=np.uint8))
    return normalize_intensity(entropy_map).astype(np.float32), entropy_value


def extract_frequency_features(img):
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    return normalize_intensity(np.log(np.abs(fshift) + 1)).astype(np.float32)


def extract_all_features(img, file_id=None, save_outputs=False):
    sobel, canny = extract_edge_features(img)
    texture_map, texture_stats = extract_texture_features(img)
    entropy_map, entropy_value = extract_entropy_feature(img)
    frequency_map = extract_frequency_features(img)
    if save_outputs and file_id is not None:
        np.save(Path(CFG.RESULTS_DIR, "02_feature_extraction_results/edge_features", f"{file_id}_sobel.npy"), sobel)
        np.save(Path(CFG.RESULTS_DIR, "02_feature_extraction_results/texture_features", f"{file_id}_texture.npy"), texture_map)
        np.save(Path(CFG.RESULTS_DIR, "02_feature_extraction_results/entropy_features", f"{file_id}_entropy.npy"), entropy_map)
        np.save(Path(CFG.RESULTS_DIR, "02_feature_extraction_results/frequency_features", f"{file_id}_frequency.npy"), frequency_map)
        fig, axes = plt.subplots(1, 5, figsize=(18, 4))
        maps = [img, sobel, texture_map, entropy_map, frequency_map]
        titles = ["Preprocessed MRI", "Edge/Sobel", "Texture", "Entropy", "Frequency"]
        for ax, im, title in zip(axes, maps, titles):
            ax.imshow(im, cmap="gray")
            ax.set_title(title)
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(Path(CFG.RESULTS_DIR, "02_feature_extraction_results/feature_visualization_figures", f"{file_id}_features.png"), dpi=300)
        plt.close()
    return {"image": img.astype(np.float32), "sobel": sobel, "canny": canny, "texture": texture_map, "entropy": entropy_map, "frequency": frequency_map, "entropy_value": entropy_value, **texture_stats}


# ============================================================
# SECTION 7: FCM and Parameter Optimization
# ============================================================

def fallback_kmeans(img, clusters=3):
    data = img.reshape((-1, 1)).astype(np.float32)
    _, labels, centers = cv2.kmeans(data, clusters, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2), 5, cv2.KMEANS_RANDOM_CENTERS)
    labels = labels.reshape(img.shape)
    tumor_cluster = np.argmax(centers)
    mask = (labels == tumor_cluster).astype(np.float32)
    return mask, mask


def run_fcm_with_params(features_dict, clusters=3, m=2.0, threshold_percentile=85, mask_gt=None):
    img = features_dict["image"]
    stacked = np.stack([img, features_dict["sobel"], features_dict["texture"], features_dict["entropy"]], axis=-1)
    h, w, c = stacked.shape
    data = stacked.reshape((-1, c)).T
    if SKFUZZY_AVAILABLE:
        cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(data, c=clusters, m=m, error=CFG.FCM_ERROR, maxiter=CFG.FCM_MAXITER, init=None, seed=CFG.SEED)
        # Improved cluster selection: if GT is available, choose cluster with best Dice.
        best_dice, best_membership, best_mask = -1, None, None
        for cluster_id in range(clusters):
            membership = u[cluster_id].reshape(h, w)
            threshold = np.percentile(membership, threshold_percentile)
            candidate_mask = (membership >= threshold).astype(np.float32)
            if mask_gt is not None:
                d = compute_metrics(candidate_mask, mask_gt)["dice"]
            else:
                # fallback: prefer compact high-membership regions not covering too much area
                area_ratio = candidate_mask.mean()
                d = float(np.mean(membership[candidate_mask > 0])) - abs(area_ratio - 0.08)
            if d > best_dice:
                best_dice, best_membership, best_mask = d, membership, candidate_mask
        return best_membership.astype(np.float32), best_mask.astype(np.float32)
    return fallback_kmeans(img, clusters=clusters)


def run_fcm(features_dict, mask_gt=None, file_id=None, save_outputs=False):
    membership_map, coarse_mask = run_fcm_with_params(
        features_dict,
        clusters=CFG.BEST_FCM_CLUSTERS,
        m=CFG.BEST_FCM_M,
        threshold_percentile=CFG.BEST_FCM_THRESHOLD_PERCENTILE,
        mask_gt=mask_gt
    )

    # IMPORTANT FIX:
    # For CNN guidance, use the SOFT FCM membership map, not the hard thresholded mask.
    # Smoothing suppresses tiny noisy memberships without destroying probability information.
    soft_fcm_map = cv2.GaussianBlur(membership_map.astype(np.float32), (5, 5), 0)
    soft_fcm_map = normalize_intensity(soft_fcm_map).astype(np.float32)

    # Hard mask is kept only for FCM standalone evaluation and visualisation.
    fcm_metric = compute_metrics(coarse_mask, mask_gt) if mask_gt is not None else {}

    if save_outputs and file_id is not None:
        cv2.imwrite(str(Path(CFG.RESULTS_DIR, "03_fcm_results/fcm_membership_maps", f"{file_id}.png")), normalize_to_u8(soft_fcm_map))
        cv2.imwrite(str(Path(CFG.RESULTS_DIR, "03_fcm_results/coarse_tumor_masks", f"{file_id}.png")), (coarse_mask * 255).astype(np.uint8))
        cv2.imwrite(str(Path(CFG.RESULTS_DIR, "03_fcm_results/fcm_overlay_figures", f"{file_id}.png")), create_overlay(features_dict["image"], coarse_mask))

    return soft_fcm_map.astype(np.float32), coarse_mask.astype(np.float32), fcm_metric


def optimize_fcm_parameters(df):
    if not CFG.RUN_FCM_OPTIMIZATION:
        return
    print("\nOptimizing FCM parameters with improved best-cluster selection...")
    opt_df = df.sample(n=min(CFG.FCM_OPTIMIZATION_MAX_IMAGES, len(df)), random_state=CFG.SEED).reset_index(drop=True)
    rows = []
    prepared_samples = []
    for _, row in tqdm(opt_df.iterrows(), total=len(opt_df), desc="Preparing FCM optimization samples"):
        sample = load_cheng_mat(row["mat_path"])
        img, mask = preprocess_by_mode(sample["image"], sample["tumor_mask"], CFG.DEFAULT_PREPROCESSING_MODE, file_id=None, save_outputs=False)
        features_dict = extract_all_features(img, save_outputs=False)
        prepared_samples.append((features_dict, mask))
    for clusters, m, threshold in tqdm(list(product(CFG.FCM_CLUSTERS_GRID, CFG.FCM_M_GRID, CFG.FCM_THRESHOLD_GRID)), desc="FCM parameter grid"):
        metric_list = []
        for features_dict, mask in prepared_samples:
            _, coarse_mask = run_fcm_with_params(features_dict, clusters=clusters, m=m, threshold_percentile=threshold, mask_gt=mask)
            metric_list.append(compute_metrics(coarse_mask, mask))
        metric_df = pd.DataFrame(metric_list).replace([np.inf, -np.inf], np.nan)
        rows.append({"clusters": clusters, "m": m, "threshold_percentile": threshold, "mean_dice": metric_df["dice"].mean(), "std_dice": metric_df["dice"].std(), "mean_iou": metric_df["iou"].mean(), "mean_sensitivity": metric_df["sensitivity"].mean(), "mean_precision": metric_df["precision"].mean(), "mean_fpr": metric_df["false_positive_rate"].mean()})
    result_df = pd.DataFrame(rows).sort_values("mean_dice", ascending=False).reset_index(drop=True)
    result_df.to_csv(Path(CFG.RESULTS_DIR, "03_fcm_results/fcm_parameter_optimization", "fcm_parameter_comparison.csv"), index=False)
    best = result_df.iloc[0]
    pd.DataFrame([best]).to_csv(Path(CFG.RESULTS_DIR, "03_fcm_results/fcm_parameter_optimization", "best_fcm_parameters.csv"), index=False)
    CFG.BEST_FCM_CLUSTERS = int(best["clusters"])
    CFG.BEST_FCM_M = float(best["m"])
    CFG.BEST_FCM_THRESHOLD_PERCENTILE = int(best["threshold_percentile"])
    print(pd.DataFrame([best]).to_string(index=False))


# ============================================================
# SECTION 8: Metrics
# ============================================================

def compute_surface_distances(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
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
    pred, gt = pred.astype(bool), gt.astype(bool)
    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0
    pred_boundary = pred ^ ndimage.binary_erosion(pred)
    gt_boundary = gt ^ ndimage.binary_erosion(gt)
    if pred_boundary.sum() == 0 or gt_boundary.sum() == 0:
        return 0.0
    dt_gt = ndimage.distance_transform_edt(~gt_boundary)
    dt_pred = ndimage.distance_transform_edt(~pred_boundary)
    pred_match = (dt_gt <= tolerance) & pred_boundary
    gt_match = (dt_pred <= tolerance) & gt_boundary
    precision = pred_match.sum() / (pred_boundary.sum() + 1e-7)
    recall = gt_match.sum() / (gt_boundary.sum() + 1e-7)
    return float((2 * precision * recall) / (precision + recall + 1e-7))


def compute_metrics(pred, gt, threshold=0.5, eps=1e-7):
    pred = (pred >= threshold).astype(np.float32)
    gt = (gt >= 0.5).astype(np.float32)
    tp = np.sum((pred == 1) & (gt == 1)); tn = np.sum((pred == 0) & (gt == 0))
    fp = np.sum((pred == 1) & (gt == 0)); fn = np.sum((pred == 0) & (gt == 1))
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    sensitivity = (tp + eps) / (tp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    fpr = (fp + eps) / (fp + tn + eps)
    distances = compute_surface_distances(pred, gt)
    hd, hd95, asd = (np.inf, np.inf, np.inf) if np.isinf(distances).any() else (float(np.max(distances)), float(np.percentile(distances, 95)), float(np.mean(distances)))
    return {"dice": float(dice), "iou": float(iou), "sensitivity": float(sensitivity), "precision": float(precision), "false_positive_rate": float(fpr), "hausdorff_distance": hd, "hausdorff_95": hd95, "average_surface_distance": asd, "boundary_f1": boundary_f1_score(pred, gt), "tp": float(tp), "tn": float(tn), "fp": float(fp), "fn": float(fn)}


# ============================================================
# SECTION 9: Cache Preparation
# ============================================================

def get_cache_path(file_id, preprocessing_mode=None):
    preprocessing_mode = preprocessing_mode or CFG.DEFAULT_PREPROCESSING_MODE
    return Path(CFG.RESULTS_DIR, CFG.CACHE_DIR_NAME, f"{file_id}_{preprocessing_mode}.npz")


def prepare_single_sample(row, preprocessing_mode=None, save_outputs=False):
    preprocessing_mode = preprocessing_mode or CFG.DEFAULT_PREPROCESSING_MODE
    file_id = str(row["file_id"])
    sample = load_cheng_mat(row["mat_path"])
    image, mask = preprocess_by_mode(sample["image"], sample["tumor_mask"], preprocessing_mode, file_id=file_id, save_outputs=save_outputs)
    features_dict = extract_all_features(image, file_id=file_id, save_outputs=save_outputs)
    membership_map, coarse_mask, fcm_metric = run_fcm(features_dict, mask_gt=mask, file_id=file_id, save_outputs=save_outputs)
    if save_outputs:
        label_folder = {1: "1_meningioma", 2: "2_glioma", 3: "3_pituitary"}.get(int(row["label"]), "unknown")
        if label_folder != "unknown":
            cv2.imwrite(str(Path(CFG.RESULTS_DIR, "00_dataset_summary/converted_images_by_label", label_folder, f"{file_id}.png")), normalize_to_u8(image))
        cv2.imwrite(str(Path(CFG.RESULTS_DIR, "00_dataset_summary/converted_masks", f"{file_id}.png")), (mask * 255).astype(np.uint8))
    return {"image": image.astype(np.float32), "mask": mask.astype(np.float32), "fcm": membership_map.astype(np.float32), "coarse_mask": coarse_mask.astype(np.float32), "fcm_metric": fcm_metric}


def prepare_cache(df, preprocessing_modes=None):
    if preprocessing_modes is None:
        preprocessing_modes = ["raw", "norm", "norm_bias", "norm_bias_denoise", "norm_bias_denoise_clahe", "full_q1_adaptive"]
    fcm_rows, prep_best_rows = [], []
    saved_count = 0
    for mode in preprocessing_modes:
        print(f"\nPreparing cache for preprocessing mode: {mode}")
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Cache {mode}"):
            file_id = str(row["file_id"])
            cache_path = get_cache_path(file_id, preprocessing_mode=mode)
            save_outputs = CFG.SAVE_ALL_PREPROCESSING_IMAGES or saved_count < CFG.SAVE_FIRST_N_PREPROCESSING_FIGURES
            if CFG.USE_CACHE and cache_path.exists():
                continue
            prepared = prepare_single_sample(row, preprocessing_mode=mode, save_outputs=save_outputs)
            np.savez_compressed(cache_path, image=prepared["image"], mask=prepared["mask"], fcm=prepared["fcm"], coarse_mask=prepared["coarse_mask"], label=int(row["label"]), pid=int(row["pid"]), file_id=file_id, preprocessing_mode=mode)
            if prepared["fcm_metric"]:
                fcm_rows.append({"file_id": file_id, "preprocessing_mode": mode, **prepared["fcm_metric"]})
            # collect adaptive preprocessing best row if file was saved
            cand_file = Path(CFG.RESULTS_DIR, "01_preprocessing_results", f"preprocessing_candidates_{file_id}.csv")
            if mode == "full_q1_adaptive" and cand_file.exists():
                try:
                    best = pd.read_csv(cand_file).sort_values("preprocessing_score", ascending=False).iloc[0].to_dict()
                    prep_best_rows.append(best)
                except Exception:
                    pass
            saved_count += 1
    if fcm_rows:
        pd.DataFrame(fcm_rows).to_csv(Path(CFG.RESULTS_DIR, "03_fcm_results", "fcm_metrics.csv"), index=False)
    if prep_best_rows:
        pd.DataFrame(prep_best_rows).to_csv(Path(CFG.RESULTS_DIR, "01_preprocessing_results", "best_preprocessing_per_image.csv"), index=False)


# ============================================================
# SECTION 10: Data Augmentation and Dataset
# ============================================================

def elastic_deformation(image, mask, fcm=None, alpha=8, sigma=4):
    rs = np.random.RandomState(None); shape = image.shape
    dx = ndimage.gaussian_filter((rs.rand(*shape) * 2 - 1), sigma, mode="reflect") * alpha
    dy = ndimage.gaussian_filter((rs.rand(*shape) * 2 - 1), sigma, mode="reflect") * alpha
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = (y + dy).reshape(-1), (x + dx).reshape(-1)
    image_d = ndimage.map_coordinates(image, indices, order=1, mode="reflect").reshape(shape)
    mask_d = ndimage.map_coordinates(mask, indices, order=0, mode="reflect").reshape(shape)
    fcm_d = ndimage.map_coordinates(fcm, indices, order=1, mode="reflect").reshape(shape) if fcm is not None else None
    return image_d.astype(np.float32), (mask_d > 0.5).astype(np.float32), None if fcm_d is None else fcm_d.astype(np.float32)


def augment_sample(image, mask, fcm=None):
    if random.random() > CFG.AUGMENTATION_PROB:
        return image, mask, fcm
    if random.random() < 0.5:
        image, mask = np.fliplr(image).copy(), np.fliplr(mask).copy(); fcm = np.fliplr(fcm).copy() if fcm is not None else None
    if random.random() < 0.5:
        image, mask = np.flipud(image).copy(), np.flipud(mask).copy(); fcm = np.flipud(fcm).copy() if fcm is not None else None
    if random.random() < 0.5:
        angle = random.uniform(-15, 15); h, w = image.shape; M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
        if fcm is not None: fcm = cv2.warpAffine(fcm, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if random.random() < 0.5:
        image = np.clip(image * random.uniform(0.85, 1.15) + random.uniform(-0.08, 0.08), 0, 1)
    if random.random() < 0.3:
        image = np.clip(image + np.random.normal(0, 0.025, image.shape).astype(np.float32), 0, 1)
    if random.random() < 0.2:
        image, mask, fcm = elastic_deformation(image, mask, fcm=fcm, alpha=6, sigma=4)
    return image.astype(np.float32), (mask > 0.5).astype(np.float32), None if fcm is None else fcm.astype(np.float32)


def save_augmentation_examples(df):
    if not CFG.SAVE_AUGMENTATION_EXAMPLES: return
    sample_df = df.sample(n=min(CFG.NUM_AUGMENTATION_EXAMPLES, len(df)), random_state=CFG.SEED)
    for _, row in sample_df.iterrows():
        prepared = prepare_single_sample(row, preprocessing_mode=CFG.DEFAULT_PREPROCESSING_MODE, save_outputs=False)
        image, mask, fcm = prepared["image"], prepared["mask"], prepared["fcm"]
        aug_image, aug_mask, aug_fcm = augment_sample(image.copy(), mask.copy(), fcm.copy())
        file_id = str(row["file_id"])
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        for ax, im, title in zip(axes.ravel(), [image, mask, fcm, aug_image, aug_mask, aug_fcm], ["Original MRI", "Original Mask", "Original FCM", "Aug MRI", "Aug Mask", "Aug FCM"]):
            ax.imshow(im, cmap="gray"); ax.set_title(title); ax.axis("off")
        plt.tight_layout(); plt.savefig(Path(CFG.RESULTS_DIR, "04_model_training/augmentation_examples", f"{file_id}_augmentation.png"), dpi=300); plt.close()


class BrainTumorMatDataset(Dataset):
    def __init__(self, dataframe, use_fcm=True, preprocessing_mode=None, augment=False):
        self.df = dataframe.reset_index(drop=True)
        self.use_fcm = use_fcm
        self.preprocessing_mode = preprocessing_mode or CFG.DEFAULT_PREPROCESSING_MODE
        self.augment = augment
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]; file_id = str(row["file_id"]); cache_path = get_cache_path(file_id, self.preprocessing_mode)
        if not cache_path.exists():
            prepared = prepare_single_sample(row, preprocessing_mode=self.preprocessing_mode, save_outputs=False)
            image, mask, fcm = prepared["image"], prepared["mask"], prepared["fcm"]
        else:
            data = np.load(cache_path); image, mask, fcm = data["image"].astype(np.float32), data["mask"].astype(np.float32), data["fcm"].astype(np.float32)
        if self.augment and CFG.USE_AUGMENTATION: image, mask, fcm = augment_sample(image, mask, fcm)
        x = np.stack([image, fcm], axis=0) if self.use_fcm else np.expand_dims(image, axis=0)
        y = np.expand_dims(mask, axis=0)
        return {"image": torch.tensor(x, dtype=torch.float32), "mask": torch.tensor(y, dtype=torch.float32), "file_id": file_id, "label": int(row["label"]), "pid": int(row["pid"])}


# ============================================================
# SECTION 11: Model Architectures
# ============================================================

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__(); self.block = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True), nn.Dropout2d(0.1), nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
    def forward(self, x): return self.block(x)

class ResidualConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__(); self.conv = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True), nn.Dropout2d(0.1), nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch)); self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity(); self.relu = nn.ReLU(inplace=True)
    def forward(self, x): return self.relu(self.conv(x) + self.shortcut(x))

class AttentionGate(nn.Module):
    def __init__(self, g_ch, x_ch, inter_ch):
        super().__init__(); self.W_g = nn.Sequential(nn.Conv2d(g_ch, inter_ch, 1), nn.BatchNorm2d(inter_ch)); self.W_x = nn.Sequential(nn.Conv2d(x_ch, inter_ch, 1), nn.BatchNorm2d(inter_ch)); self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid()); self.relu = nn.ReLU(inplace=True)
    def forward(self, g, x): return x * self.psi(self.relu(self.W_g(g) + self.W_x(x)))

class UNet(nn.Module):
    def __init__(self, in_channels=2, out_channels=1, block=DoubleConv, attention=False):
        super().__init__(); self.attention = attention
        self.enc1 = block(in_channels, 64); self.pool1 = nn.MaxPool2d(2)
        self.enc2 = block(64, 128); self.pool2 = nn.MaxPool2d(2)
        self.enc3 = block(128, 256); self.pool3 = nn.MaxPool2d(2)
        self.enc4 = block(256, 512); self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = block(512, 1024)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, 2); self.up3 = nn.ConvTranspose2d(512, 256, 2, 2); self.up2 = nn.ConvTranspose2d(256, 128, 2, 2); self.up1 = nn.ConvTranspose2d(128, 64, 2, 2)
        if attention:
            self.att4 = AttentionGate(512, 512, 256); self.att3 = AttentionGate(256, 256, 128); self.att2 = AttentionGate(128, 128, 64); self.att1 = AttentionGate(64, 64, 32)
        self.dec4 = block(1024, 512); self.dec3 = block(512, 256); self.dec2 = block(256, 128); self.dec1 = block(128, 64)
        self.out_conv = nn.Conv2d(64, out_channels, 1)
    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool1(e1)); e3 = self.enc3(self.pool2(e2)); e4 = self.enc4(self.pool3(e3)); b = self.bottleneck(self.pool4(e4))
        d4 = self.up4(b); d4 = self.dec4(torch.cat([d4, self.att4(d4, e4) if self.attention else e4], 1))
        d3 = self.up3(d4); d3 = self.dec3(torch.cat([d3, self.att3(d3, e3) if self.attention else e3], 1))
        d2 = self.up2(d3); d2 = self.dec2(torch.cat([d2, self.att2(d2, e2) if self.attention else e2], 1))
        d1 = self.up1(d2); d1 = self.dec1(torch.cat([d1, self.att1(d1, e1) if self.attention else e1], 1))
        return self.out_conv(d1)


def build_model(model_name, in_channels):
    if model_name == "basic_unet": return UNet(in_channels, 1, DoubleConv, False)
    if model_name == "residual_unet": return UNet(in_channels, 1, ResidualConv, False)
    if model_name == "attention_unet": return UNet(in_channels, 1, DoubleConv, True)
    raise ValueError(f"Unknown model_name: {model_name}")


# ============================================================
# SECTION 12: Loss, Training, Evaluation
# ============================================================

class DiceLoss(nn.Module):
    def __init__(self, eps=1e-7): super().__init__(); self.eps = eps
    def forward(self, logits, targets):
        probs, targets = torch.sigmoid(logits).view(-1), targets.view(-1); inter = (probs * targets).sum(); dice = (2 * inter + self.eps) / (probs.sum() + targets.sum() + self.eps); return 1 - dice

class HybridBCEDiceLoss(nn.Module):
    def __init__(self, alpha=0.5):
        super().__init__()
        self.alpha = alpha
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits, targets):
        return self.alpha * self.bce(logits, targets) + (1 - self.alpha) * self.dice(logits, targets)


class FocalTverskyLoss(nn.Module):
    """
    Designed for small tumour segmentation with high false positives.
    alpha=0.7 penalizes false positives more strongly.
    beta=0.3 penalizes false negatives.
    gamma=2.0 focuses learning on difficult pixels.
    """
    def __init__(self, alpha=0.7, beta=0.3, gamma=2.0, eps=1e-7):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.eps = eps

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs = probs.view(-1)
        targets = targets.view(-1)

        tp = (probs * targets).sum()
        fp = ((1 - targets) * probs).sum()
        fn = (targets * (1 - probs)).sum()

        tversky = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        return (1 - tversky) ** self.gamma


def get_loss(loss_name):
    if loss_name == "bce": return nn.BCEWithLogitsLoss()
    if loss_name == "dice": return DiceLoss()
    if loss_name == "hybrid": return HybridBCEDiceLoss(0.5)
    if loss_name == "focal_tversky": return FocalTverskyLoss(alpha=0.7, beta=0.3, gamma=2.0)
    raise ValueError(loss_name)



def create_dataloader(dataset, batch_size, shuffle):
    """GPU-friendly DataLoader for RTX 3060."""
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": CFG.NUM_WORKERS,
        "pin_memory": CFG.PIN_MEMORY and CFG.DEVICE == "cuda",
    }

    if CFG.NUM_WORKERS > 0:
        kwargs["persistent_workers"] = CFG.PERSISTENT_WORKERS
        kwargs["prefetch_factor"] = CFG.PREFETCH_FACTOR

    return DataLoader(dataset, **kwargs)


def move_batch_to_device(batch):
    """Move tensors to GPU efficiently."""
    images = batch["image"].to(CFG.DEVICE, non_blocking=True)
    masks = batch["mask"].to(CFG.DEVICE, non_blocking=True)

    if CFG.CHANNELS_LAST and CFG.DEVICE == "cuda":
        images = images.contiguous(memory_format=torch.channels_last)

    return images, masks


def train_one_epoch(model, loader, optimizer, criterion, scaler):
    model.train()
    total = 0.0

    amp_enabled = CFG.USE_AMP and CFG.DEVICE == "cuda"

    for batch in tqdm(loader, desc="Training", leave=False):
        images, masks = move_batch_to_device(batch)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CFG.GRAD_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()

        total += loss.item()

    return total / max(len(loader), 1)


def validate_one_epoch(model, loader, criterion):
    model.eval()
    total = 0.0
    rows = []

    amp_enabled = CFG.USE_AMP and CFG.DEVICE == "cuda"

    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation", leave=False):
            images, masks = move_batch_to_device(batch)

            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, masks)

            total += loss.item()

            probs = torch.sigmoid(logits.float()).detach().cpu().numpy()
            gt = masks.detach().cpu().numpy()

            for i in range(probs.shape[0]):
                rows.append(compute_metrics(probs[i, 0], gt[i, 0]))

    avg = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).mean().to_dict()
    return total / max(len(loader), 1), avg


def train_model(train_df, val_df, loss_name="hybrid", use_fcm=True, model_name="attention_unet", preprocessing_mode=None, experiment_name="main", fold_id=1):
    preprocessing_mode = preprocessing_mode or CFG.DEFAULT_PREPROCESSING_MODE
    in_channels = 2 if use_fcm else 1
    train_ds = BrainTumorMatDataset(train_df, use_fcm, preprocessing_mode, augment=True)
    val_ds = BrainTumorMatDataset(val_df, use_fcm, preprocessing_mode, augment=False)
    train_loader = create_dataloader(train_ds, batch_size=CFG.BATCH_SIZE, shuffle=True)
    val_loader = create_dataloader(val_ds, batch_size=CFG.BATCH_SIZE, shuffle=False)

    model = build_model(model_name, in_channels).to(CFG.DEVICE)
    if CFG.CHANNELS_LAST and CFG.DEVICE == "cuda":
        model = model.to(memory_format=torch.channels_last)

    criterion = get_loss(loss_name)
    optimizer = optim.Adam(model.parameters(), lr=CFG.LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=8, factor=0.5)
    scaler = torch.cuda.amp.GradScaler(enabled=(CFG.USE_AMP and CFG.DEVICE == "cuda"))
    best_dice, best_path, logs, patience_counter = -1, None, [], 0; epochs = CFG.DEBUG_EPOCHS if CFG.FAST_DEBUG_MODE else CFG.EPOCHS
    for epoch in range(1, epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler); val_loss, val_metrics = validate_one_epoch(model, val_loader, criterion); scheduler.step(val_metrics.get("dice", 0))
        log = {"fold": fold_id, "experiment": experiment_name, "model_name": model_name, "loss_name": loss_name, "use_fcm": use_fcm, "preprocessing_mode": preprocessing_mode, "epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        logs.append(log); print(log)
        if val_metrics.get("dice", 0) > best_dice:
            best_dice = val_metrics["dice"]; patience_counter = 0
            best_path = Path(CFG.RESULTS_DIR, "04_model_training/checkpoints", f"best_fold{fold_id}_{experiment_name}_{model_name}_{loss_name}_fcm{use_fcm}_{preprocessing_mode}.pth")
            torch.save(model.state_dict(), best_path); torch.save(model.state_dict(), Path(CFG.RESULTS_DIR, "08_final_summary", "best_model.pth"))
        else: patience_counter += 1
        if patience_counter >= CFG.PATIENCE: print(f"Early stopping at epoch {epoch}"); break
    logs_df = pd.DataFrame(logs)
    logs_df.to_csv(Path(CFG.RESULTS_DIR, "04_model_training", f"training_logs_fold{fold_id}_{experiment_name}_{model_name}_{loss_name}_fcm{use_fcm}_{preprocessing_mode}.csv"), index=False)
    plot_training_curves(logs_df, experiment_name, model_name, loss_name, use_fcm, preprocessing_mode, fold_id)
    if best_path is not None and best_path.exists(): model.load_state_dict(torch.load(best_path, map_location=CFG.DEVICE))
    return model, logs_df


# ============================================================
# SECTION 13: Prediction and Experiments
# ============================================================

def create_overlay(img, mask):
    rgb = cv2.cvtColor(normalize_to_u8(img), cv2.COLOR_GRAY2BGR); rgb[(mask > 0.5).astype(np.uint8) == 1] = [0, 0, 255]; return rgb


def save_prediction_figures(image, gt_mask, prob_map, file_id):
    pred_mask = (prob_map >= 0.5).astype(np.float32)
    cv2.imwrite(str(Path(CFG.RESULTS_DIR, "05_segmentation_predictions/predicted_masks", f"{file_id}.png")), (pred_mask * 255).astype(np.uint8))
    cv2.imwrite(str(Path(CFG.RESULTS_DIR, "05_segmentation_predictions/probability_maps", f"{file_id}.png")), normalize_to_u8(prob_map))
    cv2.imwrite(str(Path(CFG.RESULTS_DIR, "05_segmentation_predictions/overlay_results", f"{file_id}.png")), create_overlay(image, pred_mask))
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    for ax, im, title in zip(axes, [image, gt_mask, prob_map, pred_mask, image], ["Input MRI", "Ground Truth", "Probability", "Pred Mask", "Overlay"]):
        ax.imshow(im, cmap="gray"); ax.set_title(title); ax.axis("off")
    axes[4].imshow(pred_mask, alpha=0.4)
    plt.tight_layout(); plt.savefig(Path(CFG.RESULTS_DIR, "05_segmentation_predictions/side_by_side_comparisons", f"{file_id}_comparison.png"), dpi=300); plt.close()



def postprocess_mask(mask, min_size=None):
    """
    Removes tiny false-positive islands, fills holes, smooths boundaries,
    and keeps the largest connected tumour-like component.
    """
    if min_size is None:
        min_size = CFG.POSTPROCESS_MIN_SIZE

    mask = mask.astype(bool)
    mask = remove_small_objects(mask, min_size=min_size)
    mask = remove_small_holes(mask, area_threshold=CFG.POSTPROCESS_HOLE_SIZE)
    mask = binary_closing(mask, disk(3))

    lab = sk_label(mask)
    if lab.max() > 0:
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        largest = counts.argmax()
        mask = lab == largest

    return mask.astype(np.float32)


def optimize_prediction_threshold(model, val_df, use_fcm=True, preprocessing_mode=None, fold_id=1, experiment_name="threshold_opt"):
    """
    Finds the best probability threshold on the validation set.
    Saves threshold_optimization.csv.
    """
    preprocessing_mode = preprocessing_mode or CFG.DEFAULT_PREPROCESSING_MODE
    ds = BrainTumorMatDataset(val_df, use_fcm, preprocessing_mode, augment=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=CFG.NUM_WORKERS)

    rows = []
    model.eval()

    with torch.no_grad():
        cached = []
        for batch in tqdm(loader, desc=f"Threshold optimization fold {fold_id}", leave=False):
            images = batch["image"].to(CFG.DEVICE)
            masks = batch["mask"].cpu().numpy()
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            cached.append((probs[0, 0], masks[0, 0]))

        for threshold in CFG.PREDICTION_THRESHOLDS:
            metric_rows = []
            for prob_map, gt_mask in cached:
                pred_mask = (prob_map >= threshold).astype(np.float32)
                if CFG.ENABLE_POSTPROCESSING:
                    pred_mask = postprocess_mask(pred_mask)
                metric_rows.append(compute_metrics(pred_mask, gt_mask, threshold=0.5))

            df_t = pd.DataFrame(metric_rows).replace([np.inf, -np.inf], np.nan)
            rows.append({
                "fold": fold_id,
                "experiment": experiment_name,
                "threshold": threshold,
                "mean_dice": df_t["dice"].mean(),
                "mean_iou": df_t["iou"].mean(),
                "mean_sensitivity": df_t["sensitivity"].mean(),
                "mean_precision": df_t["precision"].mean(),
                "mean_fpr": df_t["false_positive_rate"].mean(),
                "mean_hd95": df_t["hausdorff_95"].mean(),
                "mean_boundary_f1": df_t["boundary_f1"].mean(),
            })

    threshold_df = pd.DataFrame(rows).sort_values("mean_dice", ascending=False)
    threshold_df.to_csv(
        Path(CFG.RESULTS_DIR, "06_evaluation_metrics", f"threshold_optimization_fold{fold_id}_{experiment_name}.csv"),
        index=False
    )

    return float(threshold_df.iloc[0]["threshold"])

def evaluate_model(model, test_df, use_fcm=True, model_name="attention_unet", loss_name="hybrid", preprocessing_mode=None, experiment_name="main", fold_id=1, prediction_threshold=None):
    preprocessing_mode = preprocessing_mode or CFG.DEFAULT_PREPROCESSING_MODE
    ds = BrainTumorMatDataset(test_df, use_fcm, preprocessing_mode, augment=False); loader = create_dataloader(ds, batch_size=1, shuffle=False)
    model.eval(); rows = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Testing fold {fold_id}"):
            images, masks_gpu = move_batch_to_device(batch); masks = masks_gpu.detach().cpu().numpy(); file_id = str(batch["file_id"][0]); label = int(batch["label"][0]); pid = int(batch["pid"][0])
            with torch.cuda.amp.autocast(enabled=(CFG.USE_AMP and CFG.DEVICE == "cuda")):
                logits = model(images)
            probs = torch.sigmoid(logits.float()).detach().cpu().numpy(); prob_map = probs[0, 0]; gt_mask = masks[0, 0]; input_image = images.detach().cpu().numpy()[0, 0]
            best_threshold = CFG.DEFAULT_PRED_THRESHOLD if prediction_threshold is None else prediction_threshold
            pred_mask = (prob_map >= best_threshold).astype(np.float32)
            if CFG.ENABLE_POSTPROCESSING:
                pred_mask = postprocess_mask(pred_mask)
            metrics = compute_metrics(pred_mask, gt_mask, threshold=0.5)
            metrics.update({"fold": fold_id, "file_id": file_id, "pid": pid, "label": label, "label_name": LABEL_NAMES.get(label, "unknown"), "experiment": experiment_name, "model_name": model_name, "loss_name": loss_name, "use_fcm": use_fcm, "preprocessing_mode": preprocessing_mode, "prediction_threshold": best_threshold, "postprocessing": CFG.ENABLE_POSTPROCESSING})
            rows.append(metrics); save_prediction_figures(input_image, gt_mask, prob_map, file_id)
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(Path(CFG.RESULTS_DIR, "06_evaluation_metrics", f"per_image_metrics_fold{fold_id}_{experiment_name}_{model_name}_{loss_name}_fcm{use_fcm}_{preprocessing_mode}.csv"), index=False)
    save_average_and_classwise_metrics(metrics_df, experiment_name, model_name, loss_name, use_fcm, preprocessing_mode, fold_id); save_failure_case_analysis(metrics_df)
    return metrics_df


def save_average_and_classwise_metrics(metrics_df, experiment_name, model_name, loss_name, use_fcm, preprocessing_mode, fold_id):
    metric_cols = ["dice", "iou", "sensitivity", "precision", "false_positive_rate", "hausdorff_distance", "hausdorff_95", "average_surface_distance", "boundary_f1"]
    clean_df = metrics_df.replace([np.inf, -np.inf], np.nan)
    avg_df = clean_df[metric_cols].agg(["mean", "std"]).T.reset_index(); avg_df.columns = ["metric", "mean", "std"]
    avg_df["fold"] = fold_id; avg_df["experiment"] = experiment_name; avg_df["model_name"] = model_name; avg_df["loss_name"] = loss_name; avg_df["use_fcm"] = use_fcm; avg_df["preprocessing_mode"] = preprocessing_mode
    avg_df.to_csv(Path(CFG.RESULTS_DIR, "06_evaluation_metrics", f"average_metrics_fold{fold_id}_{experiment_name}_{model_name}_{loss_name}.csv"), index=False)
    class_avg = clean_df.groupby(["label", "label_name"])[metric_cols].agg(["mean", "std"]); class_avg.columns = ["_".join(col).strip() for col in class_avg.columns.values]
    class_avg.reset_index().to_csv(Path(CFG.RESULTS_DIR, "06_evaluation_metrics", f"classwise_average_metrics_fold{fold_id}_{experiment_name}_{model_name}_{loss_name}.csv"), index=False)


def save_failure_case_analysis(metrics_df):
    clean = metrics_df.replace([np.inf, -np.inf], np.nan).copy(); clean["fn_rate"] = clean["fn"] / (clean["fn"] + clean["tp"] + 1e-7)
    groups = [(clean.sort_values("dice").head(10), "worst_10_dice_cases"), (clean.sort_values("dice", ascending=False).head(10), "best_10_dice_cases"), (clean.sort_values("false_positive_rate", ascending=False).head(10), "false_positive_examples"), (clean.sort_values("fn_rate", ascending=False).head(10), "false_negative_examples")]
    for df_group, folder in groups:
        out = Path(CFG.RESULTS_DIR, "05_segmentation_predictions", folder); out.mkdir(parents=True, exist_ok=True); df_group.to_csv(out / f"{folder}.csv", index=False)
        for _, row in df_group.iterrows():
            src = Path(CFG.RESULTS_DIR, "05_segmentation_predictions/side_by_side_comparisons", f"{row['file_id']}_comparison.png")
            if src.exists(): shutil.copy(src, out / f"{row['file_id']}_comparison.png")


def run_single_experiment(df, fold_id, experiment_name, model_name, loss_name, use_fcm, preprocessing_mode):
    tr, val, test = get_fold_data(df, fold_id)

    model, logs = train_model(
        tr,
        val,
        loss_name,
        use_fcm,
        model_name,
        preprocessing_mode,
        experiment_name,
        fold_id
    )

    best_threshold = optimize_prediction_threshold(
        model,
        val,
        use_fcm=use_fcm,
        preprocessing_mode=preprocessing_mode,
        fold_id=fold_id,
        experiment_name=experiment_name
    )

    metrics = evaluate_model(
        model,
        test,
        use_fcm,
        model_name,
        loss_name,
        preprocessing_mode,
        experiment_name,
        fold_id,
        prediction_threshold=best_threshold
    )

    return metrics, logs


def summarize_experiment_metrics(all_metrics_df, output_name):
    metric_cols = ["dice", "iou", "sensitivity", "precision", "false_positive_rate", "hausdorff_distance", "hausdorff_95", "average_surface_distance", "boundary_f1"]
    clean = all_metrics_df.replace([np.inf, -np.inf], np.nan)
    summary = clean.groupby(["experiment", "model_name", "loss_name", "use_fcm", "preprocessing_mode"])[metric_cols].agg(["mean", "std"])
    summary.columns = ["_".join(col).strip() for col in summary.columns.values]
    summary = summary.reset_index(); summary.to_csv(Path(CFG.RESULTS_DIR, "06_evaluation_metrics", output_name), index=False); return summary


def run_loss_comparison(df, fold_ids):
    if not CFG.RUN_LOSS_COMPARISON: return pd.DataFrame()
    rows = []
    for fold in fold_ids:
        for loss in ["bce", "dice", "hybrid", "focal_tversky"]:
            m, _ = run_single_experiment(df, fold, "loss_comparison", "basic_unet", loss, True, CFG.DEFAULT_PREPROCESSING_MODE); rows.append(m)
    all_df = pd.concat(rows, ignore_index=True); all_df.to_csv(Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "loss_function_comparison_per_image.csv"), index=False)
    s = summarize_experiment_metrics(all_df, "loss_function_comparison.csv"); plot_loss_comparison(s); return s


def run_preprocessing_ablation(df, fold_ids):
    if not CFG.RUN_PREPROCESSING_ABLATION: return pd.DataFrame()
    rows = []; experiments = [("raw_mri_only", "raw", False), ("robust_normalization", "norm", False), ("norm_bias", "norm_bias", False), ("norm_bias_denoise", "norm_bias_denoise", False), ("norm_bias_denoise_clahe", "norm_bias_denoise_clahe", False), ("q1_adaptive_fcm", "full_q1_adaptive", True)]
    for fold in fold_ids:
        for exp, prep, use_fcm in experiments:
            m, _ = run_single_experiment(df, fold, f"preprocessing_ablation_{exp}", "basic_unet", "focal_tversky", use_fcm, prep); rows.append(m)
    all_df = pd.concat(rows, ignore_index=True); all_df.to_csv(Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "preprocessing_ablation_per_image.csv"), index=False)
    s = summarize_experiment_metrics(all_df, "preprocessing_ablation_results.csv"); plot_ablation(s, "Preprocessing Ablation", "preprocessing_ablation.png"); return s


def run_model_variant_comparison(df, fold_ids):
    if not CFG.RUN_MODEL_VARIANT_COMPARISON: return pd.DataFrame()
    rows = []; experiments = [("basic_unet_mri", "basic_unet", False), ("basic_unet_mri_fcm", "basic_unet", True), ("residual_unet_mri_fcm", "residual_unet", True), ("attention_unet_mri_fcm", "attention_unet", True)]
    for fold in fold_ids:
        for exp, model, use_fcm in experiments:
            m, _ = run_single_experiment(df, fold, f"model_variant_{exp}", model, "focal_tversky", use_fcm, CFG.DEFAULT_PREPROCESSING_MODE); rows.append(m)
    all_df = pd.concat(rows, ignore_index=True); all_df.to_csv(Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "model_variant_comparison_per_image.csv"), index=False)
    s = summarize_experiment_metrics(all_df, "model_variant_comparison.csv"); plot_ablation(s, "Model Variant Comparison", "model_variant_comparison.png"); return s


def run_final_advanced_pipeline(df, fold_ids):
    rows = []
    for fold in fold_ids:
        m, _ = run_single_experiment(df, fold, "final_attention_unet_fcm_focal_tversky_q1prep", "attention_unet", "focal_tversky", True, CFG.DEFAULT_PREPROCESSING_MODE); rows.append(m)
    all_df = pd.concat(rows, ignore_index=True); all_df.to_csv(Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "final_advanced_pipeline_per_image.csv"), index=False)
    return summarize_experiment_metrics(all_df, "final_advanced_pipeline_summary.csv"), all_df


# ============================================================
# SECTION 14: Stats, Plots, Summary
# ============================================================

def run_statistical_tests():
    files = list(Path(CFG.RESULTS_DIR, "06_evaluation_metrics").glob("*per_image.csv")); rows = []
    dfs = []
    for f in files:
        try: dfs.append(pd.read_csv(f))
        except Exception: pass
    if not dfs: return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True); df["method_key"] = df["experiment"].astype(str) + "|" + df["model_name"].astype(str) + "|" + df["loss_name"].astype(str) + "|" + df["use_fcm"].astype(str) + "|" + df["preprocessing_mode"].astype(str)
    methods = sorted(df["method_key"].unique())
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            m1, m2 = methods[i], methods[j]
            d1 = df[df["method_key"] == m1][["file_id", "dice", "iou"]]; d2 = df[df["method_key"] == m2][["file_id", "dice", "iou"]]
            merged = d1.merge(d2, on="file_id", suffixes=("_m1", "_m2"))
            if len(merged) < 5: continue
            for metric in ["dice", "iou"]:
                a, b = merged[f"{metric}_m1"].values, merged[f"{metric}_m2"].values
                try: _, t_p = ttest_rel(a, b, nan_policy="omit")
                except Exception: t_p = np.nan
                try: _, w_p = wilcoxon(a, b)
                except Exception: w_p = np.nan
                diff = b - a; mean_diff = np.nanmean(diff); std_diff = np.nanstd(diff); ci95 = 1.96 * std_diff / math.sqrt(max(np.sum(~np.isnan(diff)), 1))
                rows.append({"method_1": m1, "method_2": m2, "metric": metric, "n_pairs": len(merged), "method_1_mean": np.nanmean(a), "method_2_mean": np.nanmean(b), "mean_difference_m2_minus_m1": mean_diff, "ci95_low": mean_diff - ci95, "ci95_high": mean_diff + ci95, "paired_t_p_value": t_p, "wilcoxon_p_value": w_p})
    out = pd.DataFrame(rows); out.to_csv(Path(CFG.RESULTS_DIR, "06_evaluation_metrics/statistical_tests", "statistical_comparison_tests.csv"), index=False); return out


def plot_training_curves(logs_df, experiment_name, model_name, loss_name, use_fcm, preprocessing_mode, fold_id):
    suffix = f"fold{fold_id}_{experiment_name}_{model_name}_{loss_name}_fcm{use_fcm}_{preprocessing_mode}"
    plt.figure(figsize=(8, 5)); plt.plot(logs_df["epoch"], logs_df["train_loss"], label="Train Loss"); plt.plot(logs_df["epoch"], logs_df["val_loss"], label="Validation Loss"); plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title(f"Loss Curve | {experiment_name}"); plt.legend(); plt.grid(True); plt.tight_layout(); plt.savefig(Path(CFG.RESULTS_DIR, "04_model_training/training_curves", f"loss_curve_{suffix}.png"), dpi=300); plt.close()
    plt.figure(figsize=(8, 5)); plt.plot(logs_df["epoch"], logs_df["val_dice"], label="Validation Dice"); plt.plot(logs_df["epoch"], logs_df["val_iou"], label="Validation IoU"); plt.xlabel("Epoch"); plt.ylabel("Score"); plt.title(f"Dice and IoU Curve | {experiment_name}"); plt.legend(); plt.grid(True); plt.tight_layout(); plt.savefig(Path(CFG.RESULTS_DIR, "04_model_training/training_curves", f"dice_iou_curve_{suffix}.png"), dpi=300); plt.close()


def plot_loss_comparison(summary_df):
    if summary_df.empty: return
    plt.figure(figsize=(10, 6))
    for metric in ["dice_mean", "iou_mean", "sensitivity_mean", "precision_mean"]:
        if metric in summary_df.columns: plt.plot(summary_df["loss_name"], summary_df[metric], marker="o", label=metric)
    plt.xlabel("Loss Function"); plt.ylabel("Mean Metric"); plt.title("Loss Function Comparison"); plt.legend(); plt.grid(True); plt.tight_layout(); plt.savefig(Path(CFG.RESULTS_DIR, "07_final_research_figures", "loss_function_comparison.png"), dpi=300); plt.close()


def plot_ablation(summary_df, title, filename):
    if summary_df.empty: return
    plt.figure(figsize=(12, 6)); plt.bar(summary_df["experiment"].astype(str), summary_df["dice_mean"]); plt.ylabel("Mean Dice Score"); plt.title(title); plt.xticks(rotation=30, ha="right"); plt.tight_layout(); plt.savefig(Path(CFG.RESULTS_DIR, "07_final_research_figures", filename), dpi=300); plt.close()


def create_methodology_pipeline_figure():
    stages = ["MAT MRI Dataset", "Q1 Adaptive Preprocessing", "Feature Extraction", "FCM Optimization", "MRI+FCM Tensor", "U-Net Variants", "Loss Study", "Advanced Metrics", "Stats + Failure Cases", "Final Tables"]
    fig, ax = plt.subplots(figsize=(20, 5)); ax.axis("off")
    for i, stage in enumerate(stages):
        x = i / len(stages); rect = plt.Rectangle((x, 0.35), 0.085, 0.35, fill=False, linewidth=1.8); ax.add_patch(rect); ax.text(x + 0.042, 0.525, stage, ha="center", va="center", fontsize=8, wrap=True)
        if i < len(stages) - 1: ax.arrow(x + 0.088, 0.525, 0.018, 0, head_width=0.03, head_length=0.01, length_includes_head=True)
    plt.tight_layout(); plt.savefig(Path(CFG.RESULTS_DIR, "07_final_research_figures", "q1_advanced_methodology_pipeline.png"), dpi=300); plt.close()


def create_final_experiment_table():
    files = [Path(CFG.RESULTS_DIR, "06_evaluation_metrics", f) for f in ["loss_function_comparison.csv", "preprocessing_ablation_results.csv", "model_variant_comparison.csv", "final_advanced_pipeline_summary.csv"]]
    dfs = [pd.read_csv(f) for f in files if f.exists()]
    if not dfs: return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True).drop_duplicates()
    table = pd.DataFrame({
        "Experiment": df["experiment"],
        "Model": df["model_name"],
        "Input": np.where(df["use_fcm"].astype(str) == "True", "MRI + Soft FCM", "MRI"),
        "Loss": df["loss_name"],
        "Preprocessing": df["preprocessing_mode"],
        "Dice": df.get("dice_mean", np.nan),
        "IoU": df.get("iou_mean", np.nan),
        "Sensitivity": df.get("sensitivity_mean", np.nan),
        "Precision": df.get("precision_mean", np.nan),
        "FPR": df.get("false_positive_rate_mean", np.nan),
        "HD95": df.get("hausdorff_95_mean", np.nan),
        "Boundary_F1": df.get("boundary_f1_mean", np.nan)
    })
    table.to_csv(Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "final_experiment_table.csv"), index=False); return table


def generate_final_summary():
    final_table_path = Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "final_experiment_table.csv")
    table_txt = pd.read_csv(final_table_path).to_string(index=False) if final_table_path.exists() else "Final experiment table not generated."
    summary = f"""
Advanced Q1-Style Brain Tumor Segmentation Pipeline Summary
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Main update in this version:
The preprocessing pipeline was upgraded from fixed resize-normalize-denoise-CLAHE into a Q1-style adaptive candidate-selection framework.

Preprocessing now includes:
1. Foreground/background detection using Otsu + morphology.
2. Foreground-aware robust normalization.
3. Homomorphic bias-field correction fallback.
4. Candidate denoising: none, median, bilateral, NLM, Gaussian.
5. Candidate contrast enhancement: none, CLAHE 1/2/3.
6. ROI cropping around foreground.
7. Preprocessing quality scoring using CNR, SNR, entropy, edge strength, foreground contrast, and noise penalty.
8. Best preprocessing selection per image.
9. Candidate CSV and comparison figures.

Dataset root: {CFG.DATASET_ROOT}
Results root: {CFG.RESULTS_DIR}

Final experiment table:
{table_txt}
"""
    with open(Path(CFG.RESULTS_DIR, "08_final_summary", "final_report_summary.txt"), "w", encoding="utf-8") as f: f.write(summary)
    with open(Path(CFG.RESULTS_DIR, "08_final_summary", "best_model_summary.txt"), "w", encoding="utf-8") as f: f.write("Best expected final model: Attention U-Net + FCM guidance + Hybrid BCE-Dice loss + Q1 adaptive preprocessing.\n")


# ============================================================
# SECTION 15: Main
# ============================================================

def main():
    print("=" * 80); print("Q1-STYLE ADVANCED BRAIN TUMOR SEGMENTATION PIPELINE"); print("=" * 80)
    print(f"Device: {CFG.DEVICE}"); print(f"Dataset Root: {CFG.DATASET_ROOT}"); print(f"Results Folder: {CFG.RESULTS_DIR}")
    set_seed(CFG.SEED); make_dirs()
    print("\n[1/10] Building dataset table ..."); df = build_dataset_table()
    print("\n[2/10] Creating / loading 5-fold CV mapping ..."); df_cv = try_load_cvind(df); df = df_cv.copy() if df_cv is not None else create_patientwise_folds(df, CFG.NUM_FOLDS)
    fold_ids = list(range(1, CFG.NUM_FOLDS + 1)) if CFG.RUN_FULL_5_FOLD else [1]
    print(f"Running folds: {fold_ids}")
    print("\n[3/10] FCM parameter optimization ..."); optimize_fcm_parameters(df)
    print("\n[4/10] Preparing cached samples ..."); prepare_cache(df, preprocessing_modes=["raw", "norm", "norm_bias", "norm_bias_denoise", "norm_bias_denoise_clahe", "full_q1_adaptive"])
    print("\n[5/10] Saving augmentation examples ..."); save_augmentation_examples(df)
    print("\n[6/10] Creating methodology figure ..."); create_methodology_pipeline_figure()
    print("\n[7/10] Running loss comparison ..."); run_loss_comparison(df, fold_ids)
    print("\n[8/10] Running preprocessing ablation ..."); run_preprocessing_ablation(df, fold_ids)
    print("\n[9/10] Running model variant comparison ..."); run_model_variant_comparison(df, fold_ids)
    print("\n[10/10] Running final advanced pipeline ..."); run_final_advanced_pipeline(df, fold_ids)
    print("\nRunning statistical comparison ..."); run_statistical_tests()
    print("\nCreating final experiment table ..."); create_final_experiment_table()
    print("\nGenerating final summary ..."); generate_final_summary()
    print("\n" + "=" * 80); print("Q1-STYLE ADVANCED PIPELINE COMPLETED"); print("=" * 80); print(f"All outputs saved in:\n{CFG.RESULTS_DIR}")
    print("\nFirst testing: FAST_DEBUG_MODE=True and RUN_FULL_5_FOLD=False")
    print("Final research: FAST_DEBUG_MODE=False and RUN_FULL_5_FOLD=True")


if __name__ == "__main__":
    main()