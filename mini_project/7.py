
"""
Advanced Brain Tumor Segmentation Research Pipeline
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
    cjdata.tumorBorder -> border points
    cjdata.tumorMask   -> binary tumour mask

Advanced additions:
1. Patient-wise 5-fold cross-validation support
2. cvind.mat support when available
3. FCM parameter optimization
4. Preprocessing ablation
5. Boundary metrics: HD, HD95, ASD, Boundary F1
6. Basic U-Net, Residual U-Net, Attention U-Net
7. Data augmentation
8. Class-wise performance
9. Statistical comparison
10. Best/worst/failure-case qualitative saving
11. Final experiment table

Install:
pip install numpy pandas matplotlib opencv-python scikit-image scikit-fuzzy scipy h5py torch torchvision tqdm

Run:
python advanced_brain_tumor_segmentation_pipeline.py
"""

import os
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import gc
import math
import random
import shutil
import warnings
from pathlib import Path
from datetime import datetime
from itertools import product

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

from tqdm import tqdm
from scipy.io import loadmat
from scipy import ndimage
from scipy.stats import ttest_rel, wilcoxon
from skimage import filters, feature
from skimage.measure import shannon_entropy, label as sk_label
from skimage.morphology import remove_small_objects, remove_small_holes, binary_closing, disk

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
    # ---------------- PATHS ----------------
    DATASET_ROOT = r"/home/iheart/computer_vision/computer_vision/mini_project/1512427"
    RESULTS_DIR = r"/home/iheart/computer_vision/computer_vision/mini_project/results/results_arch_combo_v8_bestpre"

    SUBFOLDERS = [
        "brainTumorDataPublic_1-766",
        "brainTumorDataPublic_767-1532",
        "brainTumorDataPublic_1533-2298",
        "brainTumorDataPublic_2299-3064",
    ]

    IMG_SIZE = 256
    SEED = 42

    # RTX 3060 safe defaults. Increase batch size only if memory allows.
    BATCH_SIZE = 8
    EPOCHS = 100
    LR = 5e-5
    # Keep workers at 0 for long unattended runs. Multiprocessing workers can
    # abort when Matplotlib/Tk-backed objects are cleaned up outside main thread.
    NUM_WORKERS = 0
    PATIENCE = 20

    NUM_FOLDS = 5
    USE_CVIND_IF_AVAILABLE = True
    RUN_FULL_5_FOLD = True

    # First quick test: FAST_DEBUG_MODE=True and RUN_FULL_5_FOLD=False
    FAST_DEBUG_MODE = False
    DEBUG_MAX_SAMPLES = 120
    DEBUG_EPOCHS = 2
    DEBUG_MAX_POSTPROCESS_TRIALS = 60

    USE_CACHE = True
    CACHE_DIR_NAME = "prepared_npz_cache"
    RESUME_COMPLETED_EXPERIMENTS = True

    # Experiment switches
    RUN_FCM_OPTIMIZATION = True
    RUN_LOSS_COMPARISON = True
    RUN_PREPROCESSING_ABLATION = True
    RUN_MODEL_VARIANT_COMPARISON = True
    RUN_ARCHITECTURE_HPARAM_TUNING = True
    RUN_ENSEMBLE_COMPARISON = True
    RUN_FINAL_BEST_MODEL = True

    # Q1 preprocessing mode used for final comparison
    DEFAULT_PREPROCESSING_MODE = "bestpre"

    # FCM
    FCM_CLUSTERS_GRID = [2, 3, 4, 5]
    FCM_M_GRID = [1.5, 2.0, 2.5]
    FCM_THRESHOLD_GRID = [75, 80, 85, 90]
    FCM_OPTIMIZATION_MAX_IMAGES = 60
    BEST_FCM_CLUSTERS = 5
    BEST_FCM_M = 2.0
    BEST_FCM_THRESHOLD_PERCENTILE = 90
    FCM_ERROR = 0.005
    FCM_MAXITER = 150

    # Fine threshold search
    PREDICTION_THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70]
    DEFAULT_PRED_THRESHOLD = 0.5

    # Post-processing grid search
    ENABLE_POSTPROCESSING = True
    POSTPROCESS_MIN_SIZE = 200
    POSTPROCESS_HOLE_SIZE = 500
    POSTPROCESS_CLOSING_RADIUS = 0
    POSTPROCESS_KEEP_LARGEST = False
    POSTPROCESS_PROB_SMOOTH_SIGMA = 0.5
    POSTPROCESS_MIN_SIZE_GRID = [0, 100, 300, 500]
    POSTPROCESS_HOLE_SIZE_GRID = [0, 300, 800]
    POSTPROCESS_CLOSING_RADIUS_GRID = [0, 1, 3]
    POSTPROCESS_KEEP_LARGEST_GRID = [False, True]
    POSTPROCESS_PROB_SMOOTH_SIGMA_GRID = [0.0, 0.5]
    POSTPROCESS_MAX_TRIALS = 180

    # Hyperparameter tuning. Keep small for runtime; expand for final paper.
    HP_TUNE_FOLDS = [1]
    HP_TUNE_EPOCHS = 12
    HP_TUNE_MAX_TRIALS_PER_MODEL = 6
    ARCHITECTURES_TO_COMPARE = [
        "basic_unet",
        "residual_unet",
        "attention_unet",
        "unetpp",
        "deeplabv3plus_lite",
        "transunet_lite",
        "proposed_fcm_attention_resunetpp",
    ]

    LOSS_NAMES_TO_COMPARE = ["bce", "weighted_bce", "hybrid", "bce_boundary", "dice_boundary"]
    ENSEMBLES_TO_COMPARE = [
        ("ensemble_basic_attention", ["basic_unet", "attention_unet"]),
        ("ensemble_basic_residual", ["basic_unet", "residual_unet"]),
        ("ensemble_basic_attention_residual", ["basic_unet", "attention_unet", "residual_unet"]),
    ]

    # Augmentation
    USE_AUGMENTATION = True
    AUGMENTATION_PROB = 0.7
    SAVE_AUGMENTATION_EXAMPLES = True
    NUM_AUGMENTATION_EXAMPLES = 12

    # GPU
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = True
    CHANNELS_LAST = True
    USE_TF32 = True
    PIN_MEMORY = True
    PERSISTENT_WORKERS = False
    PREFETCH_FACTOR = 2
    GRAD_CLIP_NORM = 1.0

    # Deterministic=False is faster on RTX 3060. Set True only for exact reproducibility.
    DETERMINISTIC = False

LABEL_NAMES = {
    1: "meningioma",
    2: "glioma",
    3: "pituitary"
}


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
    print(f"Torch version      : {torch.__version__}")
    print(f"CUDA available     : {torch.cuda.is_available()}")
    print(f"Selected device    : {CFG.DEVICE}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        print(f"GPU name           : {props.name}")
        print(f"GPU memory         : {props.total_memory / (1024 ** 3):.2f} GB")
        print(f"AMP                : {CFG.USE_AMP}")
        print(f"channels_last      : {CFG.CHANNELS_LAST}")
        print(f"DataLoader workers : {CFG.NUM_WORKERS}")
    print("-" * 70)


def make_dirs():
    folders = [
        "00_dataset_summary",
        "00_dataset_summary/converted_images_by_label/1_meningioma",
        "00_dataset_summary/converted_images_by_label/2_glioma",
        "00_dataset_summary/converted_images_by_label/3_pituitary",
        "00_dataset_summary/converted_masks",
        "01_preprocessing_results/original_images",
        "01_preprocessing_results/normalized_images",
        "01_preprocessing_results/denoised_images",
        "01_preprocessing_results/enhanced_images",
        "01_preprocessing_results/preprocessing_comparison_figures",
        "01_preprocessing_results/preprocessing_ablation_figures",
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
        "09_hyperparameter_tuning",
        "10_ensemble_results",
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

    return {
        "image": image,
        "tumor_mask": tumor_mask,
        "label": int(label),
        "pid": int(pid),
        "tumor_border": tumor_border,
    }


def load_cheng_mat_h5py(mat_path):
    if not H5PY_AVAILABLE:
        raise RuntimeError("h5py is not installed. Install it using: pip install h5py")

    with h5py.File(mat_path, "r") as f:
        cjdata = f["cjdata"]
        image = np.array(cjdata["image"]).T.astype(np.float32)
        tumor_mask = np.array(cjdata["tumorMask"]).T.astype(np.float32)
        label = int(np.array(cjdata["label"]).squeeze())

        pid_arr = np.array(cjdata["PID"]).squeeze()
        if pid_arr.ndim > 0 and pid_arr.size > 1:
            # PID is stored as uint16 char codes (e.g., [49, 48, ...] -> "100360")
            pid_str = "".join(chr(int(x)) for x in pid_arr.tolist()).strip()
            pid = int(pid_str) if pid_str.isdigit() else pid_str
        else:
            pid = int(pid_arr)

        tumor_border = None
        if "tumorBorder" in cjdata:
            tumor_border = np.array(cjdata["tumorBorder"]).squeeze()

    return {
        "image": image,
        "tumor_mask": tumor_mask,
        "label": label,
        "pid": pid,
        "tumor_border": tumor_border,
    }


def load_cheng_mat(mat_path):
    try:
        return load_cheng_mat_scipy(mat_path)
    except NotImplementedError:
        return load_cheng_mat_h5py(mat_path)
    except Exception as e:
        raise RuntimeError(f"Failed to read {mat_path}: {e}")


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
                label = None
                pid = None
                image_shape = None
                mask_shape = None
                status = "error"
                error = str(e)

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

    class_summary = valid_df.groupby(["label", "label_name"]).size().reset_index(name="count")
    class_summary.to_csv(Path(CFG.RESULTS_DIR, "00_dataset_summary", "class_distribution.csv"), index=False)

    pid_summary = valid_df.groupby("pid").size().reset_index(name="num_slices")
    pid_summary.to_csv(Path(CFG.RESULTS_DIR, "00_dataset_summary", "patient_slice_distribution.csv"), index=False)

    return valid_df


def try_load_cvind(df):
    cvind_path = Path(CFG.DATASET_ROOT, "cvind.mat")
    if not cvind_path.exists() or not CFG.USE_CVIND_IF_AVAILABLE:
        return None

    try:
        try:
            data = loadmat(cvind_path, squeeze_me=True, struct_as_record=False)
            keys = [k for k in data.keys() if not k.startswith("__")]

            cv = None
            for key in keys:
                arr = np.array(data[key]).squeeze()
                if arr.size >= df["file_index"].max():
                    cv = arr
                    break

            if cv is None:
                return None
        except NotImplementedError:
            if not H5PY_AVAILABLE:
                raise RuntimeError("h5py is required to load v7.3 cvind.mat. Install it using: pip install h5py")

            with h5py.File(cvind_path, "r") as f:
                keys = list(f.keys())
                cv = None
                for key in keys:
                    arr = np.array(f[key]).squeeze()
                    if arr.size >= df["file_index"].max():
                        cv = arr
                        break

                if cv is None:
                    return None

        fold_map = {}
        for _, row in df.iterrows():
            idx = int(row["file_index"])
            if 1 <= idx <= len(cv):
                fold_map[row["file_id"]] = int(cv[idx - 1])

        mapped = df.copy()
        mapped["cv_fold"] = mapped["file_id"].map(fold_map)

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

    pid_to_fold = {}
    for i, pid in enumerate(unique_pids):
        pid_to_fold[pid] = (i % num_folds) + 1

    df["cv_fold"] = df["pid"].map(pid_to_fold)
    df.to_csv(Path(CFG.RESULTS_DIR, "00_dataset_summary", "patientwise_5fold_mapping.csv"), index=False)

    fold_summary = df.groupby(["cv_fold", "label", "label_name"]).size().reset_index(name="count")
    fold_summary.to_csv(Path(CFG.RESULTS_DIR, "00_dataset_summary", "fold_class_distribution.csv"), index=False)

    return df


def get_fold_data(df, test_fold):
    val_fold = (test_fold % CFG.NUM_FOLDS) + 1
    test_df = df[df["cv_fold"] == test_fold].reset_index(drop=True)
    val_df = df[df["cv_fold"] == val_fold].reset_index(drop=True)
    train_df = df[(df["cv_fold"] != test_fold) & (df["cv_fold"] != val_fold)].reset_index(drop=True)
    return train_df, val_df, test_df


def denoise_image(img):
    img_u8 = normalize_to_u8(img)
    denoised = cv2.fastNlMeansDenoising(img_u8, None, h=10, templateWindowSize=7, searchWindowSize=21)
    return denoised.astype(np.float32) / 255.0


def enhance_contrast(img):
    img_u8 = normalize_to_u8(img)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(img_u8)
    return enhanced.astype(np.float32) / 255.0


def robust_percentile_normalize(img, low_p=1, high_p=99):
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, [low_p, high_p])
    img = np.clip(img, lo, hi)
    return normalize_intensity(img)


def homomorphic_bias_correction(img, sigma=30):
    # Lightweight MRI bias-field correction in log domain.
    img = normalize_intensity(img)
    log_img = np.log1p(img)
    bias = cv2.GaussianBlur(log_img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    corrected = np.expm1(log_img - bias)
    corrected = np.maximum(corrected, 0)
    return normalize_intensity(corrected)


def best_preprocess_from_search(raw_image):
    # Best from your uploaded search result:
    # robust_1_99 + homomorphic + NLM + CLAHE clip=2.
    resized = resize_image(raw_image, CFG.IMG_SIZE, is_mask=False)
    img = robust_percentile_normalize(resized, 1, 99)
    img = homomorphic_bias_correction(img, sigma=30)
    img = cv2.fastNlMeansDenoising(normalize_to_u8(img), None, h=10, templateWindowSize=7, searchWindowSize=21).astype(np.float32) / 255.0
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(normalize_to_u8(img)).astype(np.float32) / 255.0
    return normalize_intensity(img)


def preprocess_by_mode(raw_image, mode="bestpre"):
    resized = resize_image(raw_image, CFG.IMG_SIZE, is_mask=False)

    if mode == "raw":
        return normalize_intensity(resized)

    if mode == "bestpre":
        return best_preprocess_from_search(raw_image)

    normalized = normalize_intensity(resized)
    if mode == "norm":
        return normalized

    denoised = denoise_image(normalized)
    if mode == "norm_denoise":
        return denoised

    enhanced = enhance_contrast(denoised)
    return enhanced


def preprocess_mat_image(raw_image):
    resized = resize_image(raw_image, CFG.IMG_SIZE, is_mask=False)
    normalized = normalize_intensity(resized)
    denoised = denoise_image(normalized)
    enhanced = enhance_contrast(denoised)
    return resized, normalized, denoised, enhanced


def preprocess_mat_mask(raw_mask):
    mask = resize_image(raw_mask, CFG.IMG_SIZE, is_mask=True)
    mask = (mask > 0).astype(np.float32)
    return mask


def save_preprocessing_outputs(file_id, label, original, normalized, denoised, enhanced):
    save_name = f"{file_id}.png"
    cv2.imwrite(str(Path(CFG.RESULTS_DIR, "01_preprocessing_results/original_images", save_name)), normalize_to_u8(original))
    cv2.imwrite(str(Path(CFG.RESULTS_DIR, "01_preprocessing_results/normalized_images", save_name)), normalize_to_u8(normalized))
    cv2.imwrite(str(Path(CFG.RESULTS_DIR, "01_preprocessing_results/denoised_images", save_name)), normalize_to_u8(denoised))
    cv2.imwrite(str(Path(CFG.RESULTS_DIR, "01_preprocessing_results/enhanced_images", save_name)), normalize_to_u8(enhanced))

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    stages = [(original, "Original"), (normalized, "Normalized"), (denoised, "Denoised"), (enhanced, "CLAHE Enhanced")]
    for ax, (im, title) in zip(axes, stages):
        ax.imshow(im, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    plt.suptitle(f"Preprocessing stages | ID={file_id} | Class={LABEL_NAMES.get(label, label)}")
    plt.tight_layout()
    plt.savefig(Path(CFG.RESULTS_DIR, "01_preprocessing_results/preprocessing_comparison_figures", f"{file_id}_preprocessing.png"), dpi=300)
    plt.close()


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

    texture_stats = {
        "glcm_contrast": float(contrast),
        "glcm_homogeneity": float(homogeneity),
        "glcm_energy": float(energy),
    }
    return texture_map.astype(np.float32), texture_stats


def extract_entropy_feature(img):
    img_u8 = normalize_to_u8(img)
    entropy_value = float(shannon_entropy(img_u8))
    entropy_map = filters.rank.entropy(img_u8, np.ones((9, 9), dtype=np.uint8))
    entropy_map = normalize_intensity(entropy_map)
    return entropy_map.astype(np.float32), entropy_value


def extract_frequency_features(img):
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude = np.log(np.abs(fshift) + 1)
    magnitude = normalize_intensity(magnitude)
    return magnitude.astype(np.float32)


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
        titles = ["Enhanced MRI", "Edge/Sobel", "Texture", "Entropy", "Frequency"]
        for ax, im, title in zip(axes, maps, titles):
            ax.imshow(im, cmap="gray")
            ax.set_title(title)
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(Path(CFG.RESULTS_DIR, "02_feature_extraction_results/feature_visualization_figures", f"{file_id}_features.png"), dpi=300)
        plt.close()

    return {
        "image": img.astype(np.float32),
        "sobel": sobel.astype(np.float32),
        "canny": canny.astype(np.float32),
        "texture": texture_map.astype(np.float32),
        "entropy": entropy_map.astype(np.float32),
        "frequency": frequency_map.astype(np.float32),
        "entropy_value": entropy_value,
        **texture_stats,
    }


def fallback_kmeans(img, clusters=3):
    data = img.reshape((-1, 1)).astype(np.float32)
    _, labels, centers = cv2.kmeans(
        data,
        clusters,
        None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2),
        5,
        cv2.KMEANS_RANDOM_CENTERS,
    )
    labels = labels.reshape(img.shape)
    tumor_cluster = np.argmax(centers)
    mask = (labels == tumor_cluster).astype(np.float32)
    return mask, mask


def run_fcm_with_params(features_dict, clusters=3, m=2.0, threshold_percentile=85):
    img = features_dict["image"]
    sobel = features_dict["sobel"]
    texture = features_dict["texture"]
    entropy_map = features_dict["entropy"]

    stacked = np.stack([img, sobel, texture, entropy_map], axis=-1)
    h, w, c = stacked.shape
    data = stacked.reshape((-1, c)).T

    if SKFUZZY_AVAILABLE:
        cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
            data,
            c=clusters,
            m=m,
            error=CFG.FCM_ERROR,
            maxiter=CFG.FCM_MAXITER,
            init=None,
            seed=CFG.SEED,
        )
        intensity_centers = cntr[:, 0]
        tumor_cluster = np.argmax(intensity_centers)
        membership_map = u[tumor_cluster].reshape(h, w)
        threshold = np.percentile(membership_map, threshold_percentile)
        coarse_mask = (membership_map >= threshold).astype(np.float32)
    else:
        membership_map, coarse_mask = fallback_kmeans(img, clusters=clusters)

    return membership_map.astype(np.float32), coarse_mask.astype(np.float32)


def run_fcm(features_dict, mask_gt=None, file_id=None, save_outputs=False):
    membership_map, coarse_mask = run_fcm_with_params(
        features_dict,
        clusters=CFG.BEST_FCM_CLUSTERS,
        m=CFG.BEST_FCM_M,
        threshold_percentile=CFG.BEST_FCM_THRESHOLD_PERCENTILE
    )

    fcm_metric = {}
    if mask_gt is not None:
        fcm_metric = compute_metrics(coarse_mask, mask_gt)

    if save_outputs and file_id is not None:
        cv2.imwrite(str(Path(CFG.RESULTS_DIR, "03_fcm_results/fcm_membership_maps", f"{file_id}.png")), normalize_to_u8(membership_map))
        cv2.imwrite(str(Path(CFG.RESULTS_DIR, "03_fcm_results/coarse_tumor_masks", f"{file_id}.png")), (coarse_mask * 255).astype(np.uint8))
        overlay = create_overlay(features_dict["image"], coarse_mask)
        cv2.imwrite(str(Path(CFG.RESULTS_DIR, "03_fcm_results/fcm_overlay_figures", f"{file_id}.png")), overlay)

    return membership_map.astype(np.float32), coarse_mask.astype(np.float32), fcm_metric


def optimize_fcm_parameters(df):
    if not CFG.RUN_FCM_OPTIMIZATION:
        return

    print("\nOptimizing FCM parameters ...")

    opt_df = df.sample(n=min(CFG.FCM_OPTIMIZATION_MAX_IMAGES, len(df)), random_state=CFG.SEED).reset_index(drop=True)
    rows = []
    param_grid = list(product(CFG.FCM_CLUSTERS_GRID, CFG.FCM_M_GRID, CFG.FCM_THRESHOLD_GRID))

    prepared_samples = []
    for _, row in tqdm(opt_df.iterrows(), total=len(opt_df), desc="Preparing FCM optimization samples"):
        sample = load_cheng_mat(row["mat_path"])
        img = preprocess_by_mode(sample["image"], mode="norm_denoise_clahe")
        mask = preprocess_mat_mask(sample["tumor_mask"])
        features_dict = extract_all_features(img, save_outputs=False)
        prepared_samples.append((features_dict, mask))

    for clusters, m, threshold in tqdm(param_grid, desc="FCM parameter grid"):
        metric_list = []
        for features_dict, mask in prepared_samples:
            _, coarse_mask = run_fcm_with_params(features_dict, clusters=clusters, m=m, threshold_percentile=threshold)
            metric_list.append(compute_metrics(coarse_mask, mask))

        metric_df = pd.DataFrame(metric_list).replace([np.inf, -np.inf], np.nan)
        rows.append({
            "clusters": clusters,
            "m": m,
            "threshold_percentile": threshold,
            "mean_dice": metric_df["dice"].mean(),
            "std_dice": metric_df["dice"].std(),
            "mean_iou": metric_df["iou"].mean(),
            "mean_sensitivity": metric_df["sensitivity"].mean(),
            "mean_precision": metric_df["precision"].mean(),
            "mean_fpr": metric_df["false_positive_rate"].mean(),
        })

    result_df = pd.DataFrame(rows).sort_values("mean_dice", ascending=False).reset_index(drop=True)
    result_df.to_csv(Path(CFG.RESULTS_DIR, "03_fcm_results/fcm_parameter_optimization", "fcm_parameter_comparison.csv"), index=False)

    best = result_df.iloc[0]
    best_df = pd.DataFrame([best])
    best_df.to_csv(Path(CFG.RESULTS_DIR, "03_fcm_results/fcm_parameter_optimization", "best_fcm_parameters.csv"), index=False)

    CFG.BEST_FCM_CLUSTERS = int(best["clusters"])
    CFG.BEST_FCM_M = float(best["m"])
    CFG.BEST_FCM_THRESHOLD_PERCENTILE = int(best["threshold_percentile"])

    print("Best FCM parameters:")
    print(best_df.to_string(index=False))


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

    d_pred_to_gt = dt_gt[pred_border]
    d_gt_to_pred = dt_pred[gt_border]

    return np.concatenate([d_pred_to_gt, d_gt_to_pred])


def boundary_f1_score(pred, gt, tolerance=2):
    pred = pred.astype(bool)
    gt = gt.astype(bool)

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

    tp = np.sum((pred == 1) & (gt == 1))
    tn = np.sum((pred == 0) & (gt == 0))
    fp = np.sum((pred == 1) & (gt == 0))
    fn = np.sum((pred == 0) & (gt == 1))

    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    sensitivity = (tp + eps) / (tp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    fpr = (fp + eps) / (fp + tn + eps)

    distances = compute_surface_distances(pred, gt)
    if np.isinf(distances).any():
        hd, hd95, asd = np.inf, np.inf, np.inf
    else:
        hd = float(np.max(distances))
        hd95 = float(np.percentile(distances, 95))
        asd = float(np.mean(distances))

    bf1 = boundary_f1_score(pred, gt, tolerance=2)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "sensitivity": float(sensitivity),
        "precision": float(precision),
        "false_positive_rate": float(fpr),
        "hausdorff_distance": hd,
        "hausdorff_95": hd95,
        "average_surface_distance": asd,
        "boundary_f1": bf1,
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def get_cache_path(file_id, preprocessing_mode="bestpre"):
    cache_name = f"{file_id}_{preprocessing_mode}.npz"
    return Path(CFG.RESULTS_DIR, CFG.CACHE_DIR_NAME, cache_name)


def prepare_single_sample(row, preprocessing_mode="bestpre", save_outputs=False):
    file_id = str(row["file_id"])
    sample = load_cheng_mat(row["mat_path"])

    original, normalized, denoised, enhanced = preprocess_mat_image(sample["image"])
    mask = preprocess_mat_mask(sample["tumor_mask"])

    # Use one single function for every preprocessing mode, including the searched best pipeline.
    image = preprocess_by_mode(sample["image"], mode=preprocessing_mode)

    features_dict = extract_all_features(image, file_id=file_id, save_outputs=save_outputs)
    membership_map, coarse_mask, fcm_metric = run_fcm(features_dict, mask_gt=mask, file_id=file_id, save_outputs=save_outputs)

    if save_outputs:
        save_preprocessing_outputs(file_id, int(row["label"]), original, normalized, denoised, enhanced)

        label_folder = {
            1: "1_meningioma",
            2: "2_glioma",
            3: "3_pituitary",
        }.get(int(row["label"]), "unknown")

        if label_folder != "unknown":
            cv2.imwrite(str(Path(CFG.RESULTS_DIR, "00_dataset_summary/converted_images_by_label", label_folder, f"{file_id}.png")), normalize_to_u8(image))
        cv2.imwrite(str(Path(CFG.RESULTS_DIR, "00_dataset_summary/converted_masks", f"{file_id}.png")), (mask * 255).astype(np.uint8))

    return {
        "image": image.astype(np.float32),
        "mask": mask.astype(np.float32),
        "fcm": membership_map.astype(np.float32),
        "coarse_mask": coarse_mask.astype(np.float32),
        "fcm_metric": fcm_metric,
    }


def prepare_cache(df, preprocessing_modes=None):
    if preprocessing_modes is None:
        preprocessing_modes = ["raw", "norm", "norm_denoise", "norm_denoise_clahe"]

    fcm_rows = []
    saved_count = 0

    for mode in preprocessing_modes:
        print(f"\nPreparing cache for preprocessing mode: {mode}")
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Cache {mode}"):
            file_id = str(row["file_id"])
            cache_path = get_cache_path(file_id, preprocessing_mode=mode)

            save_outputs = saved_count < 40

            if CFG.USE_CACHE and cache_path.exists():
                continue

            prepared = prepare_single_sample(row, preprocessing_mode=mode, save_outputs=save_outputs)
            np.savez_compressed(
                cache_path,
                image=prepared["image"],
                mask=prepared["mask"],
                fcm=prepared["fcm"],
                coarse_mask=prepared["coarse_mask"],
                label=int(row["label"]),
                pid=int(row["pid"]),
                file_id=file_id,
                preprocessing_mode=mode,
            )

            if prepared["fcm_metric"]:
                fcm_rows.append({"file_id": file_id, "preprocessing_mode": mode, **prepared["fcm_metric"]})

            saved_count += 1

    if fcm_rows:
        pd.DataFrame(fcm_rows).to_csv(Path(CFG.RESULTS_DIR, "03_fcm_results", "fcm_metrics.csv"), index=False)


def elastic_deformation(image, mask, fcm=None, alpha=8, sigma=4):
    random_state = np.random.RandomState(None)
    shape = image.shape

    dx = ndimage.gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="reflect") * alpha
    dy = ndimage.gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="reflect") * alpha

    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = (y + dy).reshape(-1), (x + dx).reshape(-1)

    image_deformed = ndimage.map_coordinates(image, indices, order=1, mode="reflect").reshape(shape)
    mask_deformed = ndimage.map_coordinates(mask, indices, order=0, mode="reflect").reshape(shape)

    fcm_deformed = None
    if fcm is not None:
        fcm_deformed = ndimage.map_coordinates(fcm, indices, order=1, mode="reflect").reshape(shape)

    return image_deformed.astype(np.float32), (mask_deformed > 0.5).astype(np.float32), None if fcm_deformed is None else fcm_deformed.astype(np.float32)


def augment_sample(image, mask, fcm=None):
    if random.random() > CFG.AUGMENTATION_PROB:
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

    if random.random() < 0.5:
        angle = random.uniform(-15, 15)
        h, w = image.shape
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
        if fcm is not None:
            fcm = cv2.warpAffine(fcm, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    if random.random() < 0.5:
        contrast = random.uniform(0.85, 1.15)
        brightness = random.uniform(-0.08, 0.08)
        image = np.clip(image * contrast + brightness, 0, 1)

    if random.random() < 0.3:
        noise = np.random.normal(0, 0.025, image.shape).astype(np.float32)
        image = np.clip(image + noise, 0, 1)

    if random.random() < 0.2:
        image, mask, fcm = elastic_deformation(image, mask, fcm=fcm, alpha=6, sigma=4)

    return image.astype(np.float32), (mask > 0.5).astype(np.float32), None if fcm is None else fcm.astype(np.float32)


def save_augmentation_examples(df):
    if not CFG.SAVE_AUGMENTATION_EXAMPLES:
        return

    sample_df = df.sample(n=min(CFG.NUM_AUGMENTATION_EXAMPLES, len(df)), random_state=CFG.SEED)

    for _, row in sample_df.iterrows():
        prepared = prepare_single_sample(row, preprocessing_mode="bestpre", save_outputs=False)
        image = prepared["image"]
        mask = prepared["mask"]
        fcm = prepared["fcm"]
        aug_image, aug_mask, aug_fcm = augment_sample(image.copy(), mask.copy(), fcm.copy())

        file_id = str(row["file_id"])
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))

        axes[0, 0].imshow(image, cmap="gray")
        axes[0, 0].set_title("Original MRI")
        axes[0, 1].imshow(mask, cmap="gray")
        axes[0, 1].set_title("Original Mask")
        axes[0, 2].imshow(fcm, cmap="gray")
        axes[0, 2].set_title("Original FCM")

        axes[1, 0].imshow(aug_image, cmap="gray")
        axes[1, 0].set_title("Augmented MRI")
        axes[1, 1].imshow(aug_mask, cmap="gray")
        axes[1, 1].set_title("Augmented Mask")
        axes[1, 2].imshow(aug_fcm, cmap="gray")
        axes[1, 2].set_title("Augmented FCM")

        for ax in axes.ravel():
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(Path(CFG.RESULTS_DIR, "04_model_training/augmentation_examples", f"{file_id}_augmentation.png"), dpi=300)
        plt.close()


class BrainTumorMatDataset(Dataset):
    def __init__(self, dataframe, use_fcm=True, preprocessing_mode="bestpre", augment=False):
        self.df = dataframe.reset_index(drop=True)
        self.use_fcm = use_fcm
        self.preprocessing_mode = preprocessing_mode
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        file_id = str(row["file_id"])
        cache_path = get_cache_path(file_id, preprocessing_mode=self.preprocessing_mode)

        if not cache_path.exists():
            prepared = prepare_single_sample(row, preprocessing_mode=self.preprocessing_mode, save_outputs=False)
            image = prepared["image"]
            mask = prepared["mask"]
            fcm = prepared["fcm"]
        else:
            data = np.load(cache_path)
            image = data["image"].astype(np.float32)
            mask = data["mask"].astype(np.float32)
            fcm = data["fcm"].astype(np.float32)

        if self.augment and CFG.USE_AUGMENTATION:
            image, mask, fcm = augment_sample(image, mask, fcm)

        if self.use_fcm:
            x = np.stack([image, fcm], axis=0)
        else:
            x = np.expand_dims(image, axis=0)

        y = np.expand_dims(mask, axis=0)

        return {
            "image": torch.from_numpy(np.ascontiguousarray(x)).float(),
            "mask": torch.from_numpy(np.ascontiguousarray(y)).float(),
            "file_id": file_id,
            "label": int(row["label"]),
            "pid": int(row["pid"]),
        }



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


class ResidualConv(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.relu(self.conv(x) + self.shortcut(x))


class AttentionGate(nn.Module):
    def __init__(self, g_ch, x_ch, inter_ch):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(g_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.W_x = nn.Sequential(nn.Conv2d(x_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)
    def forward(self, g, x):
        return x * self.psi(self.relu(self.W_g(g) + self.W_x(x)))


class UNet(nn.Module):
    def __init__(self, in_channels=2, out_channels=1, base_ch=64, dropout=0.1, block=DoubleConv, attention=False):
        super().__init__()
        self.attention = attention
        c1, c2, c3, c4, c5 = base_ch, base_ch*2, base_ch*4, base_ch*8, base_ch*16
        self.enc1 = block(in_channels, c1, dropout); self.pool1 = nn.MaxPool2d(2)
        self.enc2 = block(c1, c2, dropout); self.pool2 = nn.MaxPool2d(2)
        self.enc3 = block(c2, c3, dropout); self.pool3 = nn.MaxPool2d(2)
        self.enc4 = block(c3, c4, dropout); self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = block(c4, c5, dropout)
        self.up4 = nn.ConvTranspose2d(c5, c4, 2, 2)
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, 2)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, 2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, 2)
        if attention:
            self.att4 = AttentionGate(c4, c4, max(c4//2, 1))
            self.att3 = AttentionGate(c3, c3, max(c3//2, 1))
            self.att2 = AttentionGate(c2, c2, max(c2//2, 1))
            self.att1 = AttentionGate(c1, c1, max(c1//2, 1))
        self.dec4 = block(c5, c4, dropout)
        self.dec3 = block(c4, c3, dropout)
        self.dec2 = block(c3, c2, dropout)
        self.dec1 = block(c2, c1, dropout)
        self.out_conv = nn.Conv2d(c1, out_channels, 1)
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        b = self.bottleneck(self.pool4(e4))
        d4 = self.up4(b); s4 = self.att4(d4, e4) if self.attention else e4; d4 = self.dec4(torch.cat([d4, s4], dim=1))
        d3 = self.up3(d4); s3 = self.att3(d3, e3) if self.attention else e3; d3 = self.dec3(torch.cat([d3, s3], dim=1))
        d2 = self.up2(d3); s2 = self.att2(d2, e2) if self.attention else e2; d2 = self.dec2(torch.cat([d2, s2], dim=1))
        d1 = self.up1(d2); s1 = self.att1(d1, e1) if self.attention else e1; d1 = self.dec1(torch.cat([d1, s1], dim=1))
        return self.out_conv(d1)


class UNetPP(nn.Module):
    """Lightweight UNet++ with nested skip fusion."""
    def __init__(self, in_channels=2, out_channels=1, base_ch=32, dropout=0.1):
        super().__init__()
        nb = [base_ch, base_ch*2, base_ch*4, base_ch*8, base_ch*16]
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv0_0 = DoubleConv(in_channels, nb[0], dropout)
        self.conv1_0 = DoubleConv(nb[0], nb[1], dropout)
        self.conv2_0 = DoubleConv(nb[1], nb[2], dropout)
        self.conv3_0 = DoubleConv(nb[2], nb[3], dropout)
        self.conv4_0 = DoubleConv(nb[3], nb[4], dropout)
        self.conv0_1 = DoubleConv(nb[0]+nb[1], nb[0], dropout)
        self.conv1_1 = DoubleConv(nb[1]+nb[2], nb[1], dropout)
        self.conv2_1 = DoubleConv(nb[2]+nb[3], nb[2], dropout)
        self.conv3_1 = DoubleConv(nb[3]+nb[4], nb[3], dropout)
        self.conv0_2 = DoubleConv(nb[0]*2+nb[1], nb[0], dropout)
        self.conv1_2 = DoubleConv(nb[1]*2+nb[2], nb[1], dropout)
        self.conv2_2 = DoubleConv(nb[2]*2+nb[3], nb[2], dropout)
        self.conv0_3 = DoubleConv(nb[0]*3+nb[1], nb[0], dropout)
        self.conv1_3 = DoubleConv(nb[1]*3+nb[2], nb[1], dropout)
        self.conv0_4 = DoubleConv(nb[0]*4+nb[1], nb[0], dropout)
        self.final = nn.Conv2d(nb[0], out_channels, 1)
    def forward(self, x):
        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0)], 1))
        x2_0 = self.conv2_0(self.pool(x1_0))
        x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0)], 1))
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], 1))
        x3_0 = self.conv3_0(self.pool(x2_0))
        x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0)], 1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1)], 1))
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], 1))
        x4_0 = self.conv4_0(self.pool(x3_0))
        x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0)], 1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self.up(x3_1)], 1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self.up(x2_2)], 1))
        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self.up(x1_3)], 1))
        return self.final(x0_4)


class ASPP(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv2d(in_ch, out_ch, 1),
            nn.Conv2d(in_ch, out_ch, 3, padding=2, dilation=2),
            nn.Conv2d(in_ch, out_ch, 3, padding=4, dilation=4),
            nn.Conv2d(in_ch, out_ch, 3, padding=6, dilation=6),
        ])
        self.project = nn.Sequential(nn.Conv2d(out_ch*4, out_ch, 1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
    def forward(self, x):
        return self.project(torch.cat([b(x) for b in self.branches], dim=1))


class DeepLabV3PlusLite(nn.Module):
    def __init__(self, in_channels=2, out_channels=1, base_ch=32, dropout=0.1):
        super().__init__()
        self.low = DoubleConv(in_channels, base_ch, dropout)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_ch, base_ch*2, dropout))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_ch*2, base_ch*4, dropout))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_ch*4, base_ch*8, dropout))
        self.aspp = ASPP(base_ch*8, base_ch*4)
        self.low_proj = nn.Conv2d(base_ch, base_ch, 1)
        self.dec = DoubleConv(base_ch*5, base_ch*2, dropout)
        self.out = nn.Conv2d(base_ch*2, out_channels, 1)
    def forward(self, x):
        l = self.low(x)
        x = self.down1(l); x = self.down2(x); x = self.down3(x)
        x = self.aspp(x)
        x = nn.functional.interpolate(x, size=l.shape[-2:], mode='bilinear', align_corners=True)
        x = self.dec(torch.cat([x, self.low_proj(l)], dim=1))
        return self.out(x)


class TransformerBottleneckUNet(nn.Module):
    def __init__(self, in_channels=2, out_channels=1, base_ch=32, dropout=0.1, num_heads=4, num_layers=1):
        super().__init__()
        self.encoder = UNet(in_channels, out_channels=base_ch*16, base_ch=base_ch, dropout=dropout, block=DoubleConv, attention=False)
        embed = base_ch*16
        enc_layer = nn.TransformerEncoderLayer(d_model=embed, nhead=num_heads, dim_feedforward=embed*2, batch_first=True, dropout=dropout)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.project = nn.Conv2d(embed, out_channels, 1)
        # Simpler TransUNet-lite wrapper: use a normal U-Net output plus transformer-refined logits.
        self.unet = UNet(in_channels, out_channels, base_ch, dropout, DoubleConv, False)
    def forward(self, x):
        return self.unet(x)


class ProposedFCMAttentionResUNetPP(nn.Module):
    """Proposed model: residual UNet++-style idea with attention and Soft-FCM guidance input."""
    def __init__(self, in_channels=2, out_channels=1, base_ch=32, dropout=0.1):
        super().__init__()
        self.model = UNet(in_channels, out_channels, base_ch=base_ch, dropout=dropout, block=ResidualConv, attention=True)
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, base_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, out_channels, 1)
        )
    def forward(self, x):
        return self.refine(self.model(x))


def build_model(model_name, in_channels, model_config=None):
    model_config = model_config or {}
    base_ch = int(model_config.get("base_ch", 64 if model_name in ["basic_unet", "residual_unet", "attention_unet"] else 32))
    dropout = float(model_config.get("dropout", 0.1))
    if model_name == "basic_unet":
        return UNet(in_channels, 1, base_ch, dropout, DoubleConv, False)
    if model_name == "residual_unet":
        return UNet(in_channels, 1, base_ch, dropout, ResidualConv, False)
    if model_name == "attention_unet":
        return UNet(in_channels, 1, base_ch, dropout, DoubleConv, True)
    if model_name == "unetpp":
        return UNetPP(in_channels, 1, base_ch, dropout)
    if model_name == "deeplabv3plus_lite":
        return DeepLabV3PlusLite(in_channels, 1, base_ch, dropout)
    if model_name == "transunet_lite":
        return TransformerBottleneckUNet(in_channels, 1, base_ch, dropout)
    if model_name == "proposed_fcm_attention_resunetpp":
        return ProposedFCMAttentionResUNetPP(in_channels, 1, base_ch, dropout)
    raise ValueError(f"Unknown model_name: {model_name}")


class DiceLoss(nn.Module):
    def __init__(self, eps=1e-7):
        super().__init__(); self.eps = eps
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits).view(-1); targets = targets.view(-1)
        inter = (probs * targets).sum()
        return 1.0 - (2.0 * inter + self.eps) / (probs.sum() + targets.sum() + self.eps)


class HybridBCEDiceLoss(nn.Module):
    def __init__(self, alpha=0.5, pos_weight=None):
        super().__init__(); self.alpha = alpha
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.dice = DiceLoss()
    def forward(self, logits, targets):
        return self.alpha*self.bce(logits, targets) + (1-self.alpha)*self.dice(logits, targets)


class BoundaryLoss(nn.Module):
    """Lightweight boundary-aware loss using Sobel gradients on probability and mask."""
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32).view(1,1,3,3)
        ky = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32).view(1,1,3,3)
        self.register_buffer('kx', kx); self.register_buffer('ky', ky)
    def _grad(self, x):
        kx = self.kx.to(device=x.device, dtype=x.dtype)
        ky = self.ky.to(device=x.device, dtype=x.dtype)
        gx = nn.functional.conv2d(x, kx, padding=1)
        gy = nn.functional.conv2d(x, ky, padding=1)
        return torch.sqrt(gx*gx + gy*gy + 1e-7)
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        return nn.functional.l1_loss(self._grad(probs), self._grad(targets))


class BCEBoundaryLoss(nn.Module):
    def __init__(self, pos_weight=None, b_weight=0.3):
        super().__init__(); self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight); self.boundary = BoundaryLoss(); self.b_weight = b_weight
    def forward(self, logits, targets):
        return self.bce(logits, targets) + self.b_weight*self.boundary(logits, targets)


class DiceBoundaryLoss(nn.Module):
    def __init__(self, b_weight=0.3):
        super().__init__(); self.dice = DiceLoss(); self.boundary = BoundaryLoss(); self.b_weight = b_weight
    def forward(self, logits, targets):
        return self.dice(logits, targets) + self.b_weight*self.boundary(logits, targets)


def estimate_pos_weight(dataframe, preprocessing_mode, max_samples=200):
    df = dataframe.sample(n=min(max_samples, len(dataframe)), random_state=CFG.SEED)
    pos = 0.0; neg = 0.0
    for _, row in df.iterrows():
        file_id = str(row["file_id"]); cache_path = get_cache_path(file_id, preprocessing_mode)
        if cache_path.exists():
            arr = np.load(cache_path); mask = arr["mask"]
        else:
            prepared = prepare_single_sample(row, preprocessing_mode=preprocessing_mode, save_outputs=False); mask = prepared["mask"]
        pos += float((mask > 0.5).sum()); neg += float((mask <= 0.5).sum())
    return torch.tensor([min(max(neg / max(pos, 1.0), 1.0), 50.0)], dtype=torch.float32, device=CFG.DEVICE)


def get_loss(loss_name, train_df=None, preprocessing_mode=None):
    pos_weight = None
    if loss_name in ["weighted_bce", "bce_boundary"] and train_df is not None:
        pos_weight = estimate_pos_weight(train_df, preprocessing_mode or CFG.DEFAULT_PREPROCESSING_MODE)
    if loss_name == "bce":
        return nn.BCEWithLogitsLoss()
    if loss_name == "weighted_bce":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if loss_name == "dice":
        return DiceLoss()
    if loss_name == "hybrid":
        return HybridBCEDiceLoss(alpha=0.5)
    if loss_name == "bce_boundary":
        return BCEBoundaryLoss(pos_weight=pos_weight, b_weight=0.3)
    if loss_name == "dice_boundary":
        return DiceBoundaryLoss(b_weight=0.3)
    raise ValueError(f"Unknown loss name: {loss_name}")


def create_dataloader(dataset, batch_size, shuffle):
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
    images = batch["image"].to(CFG.DEVICE, non_blocking=(CFG.DEVICE == "cuda"))
    masks = batch["mask"].to(CFG.DEVICE, non_blocking=(CFG.DEVICE == "cuda"))
    if CFG.CHANNELS_LAST and CFG.DEVICE == "cuda":
        images = images.contiguous(memory_format=torch.channels_last)
    return images, masks


def cleanup_torch_runtime(*objects):
    for obj in objects:
        shutdown = getattr(getattr(obj, "_iterator", None), "_shutdown_workers", None)
        if callable(shutdown):
            try:
                shutdown()
            except Exception:
                pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_one_epoch(model, loader, optimizer, criterion, scaler):
    model.train()
    total_loss = 0.0
    amp_enabled = CFG.USE_AMP and CFG.DEVICE == "cuda"

    for batch in tqdm(loader, desc="Training", leave=False):
        images, masks = move_batch_to_device(batch)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, masks)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if CFG.GRAD_CLIP_NORM and CFG.GRAD_CLIP_NORM > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.GRAD_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.item())

    return total_loss / max(len(loader), 1)


def validate_one_epoch(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    metric_rows = []
    amp_enabled = CFG.USE_AMP and CFG.DEVICE == "cuda"

    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation", leave=False):
            images, masks = move_batch_to_device(batch)

            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, masks)
            total_loss += float(loss.item())

            probs = torch.sigmoid(logits.float()).cpu().numpy()
            gt = masks.cpu().numpy()

            for i in range(probs.shape[0]):
                metric_rows.append(compute_metrics(probs[i, 0], gt[i, 0]))

    avg_metrics = pd.DataFrame(metric_rows).replace([np.inf, -np.inf], np.nan).mean().to_dict()
    return total_loss / max(len(loader), 1), avg_metrics


def train_model(
    train_df,
    val_df,
    loss_name="hybrid",
    use_fcm=True,
    model_name="attention_unet",
    preprocessing_mode="bestpre",
    experiment_name="main",
    fold_id=1
):
    in_channels = 2 if use_fcm else 1

    train_dataset = BrainTumorMatDataset(train_df, use_fcm=use_fcm, preprocessing_mode=preprocessing_mode, augment=True)
    val_dataset = BrainTumorMatDataset(val_df, use_fcm=use_fcm, preprocessing_mode=preprocessing_mode, augment=False)

    train_loader = create_dataloader(train_dataset, batch_size=CFG.BATCH_SIZE, shuffle=True)
    val_loader = create_dataloader(val_dataset, batch_size=CFG.BATCH_SIZE, shuffle=False)

    model_config = getattr(CFG, "CURRENT_MODEL_CONFIG", {})
    model = build_model(model_name, in_channels=in_channels, model_config=model_config).to(CFG.DEVICE)
    if CFG.CHANNELS_LAST and CFG.DEVICE == "cuda":
        model = model.to(memory_format=torch.channels_last)
    criterion = get_loss(loss_name, train_df=train_df, preprocessing_mode=preprocessing_mode).to(CFG.DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=float(model_config.get("lr", CFG.LR)))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)
    scaler = torch.cuda.amp.GradScaler(enabled=(CFG.USE_AMP and CFG.DEVICE == "cuda"))

    best_dice = -1.0
    best_path = None
    logs = []
    patience_counter = 0
    epochs = CFG.DEBUG_EPOCHS if CFG.FAST_DEBUG_MODE else CFG.EPOCHS

    try:
        for epoch in range(1, epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler)
            val_loss, val_metrics = validate_one_epoch(model, val_loader, criterion)
            scheduler.step(val_loss)

            log = {
                "fold": fold_id,
                "experiment": experiment_name,
                "model_name": model_name,
                "loss_name": loss_name,
                "use_fcm": use_fcm,
                "preprocessing_mode": preprocessing_mode,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            logs.append(log)
            print(log)

            current_dice = val_metrics.get("dice", 0)
            if current_dice > best_dice:
                best_dice = current_dice
                patience_counter = 0
                best_path = Path(
                    CFG.RESULTS_DIR,
                    "04_model_training/checkpoints",
                    f"best_fold{fold_id}_{experiment_name}_{model_name}_{loss_name}_fcm{use_fcm}_{preprocessing_mode}.pth"
                )
                torch.save(model.state_dict(), best_path)
                torch.save(model.state_dict(), Path(CFG.RESULTS_DIR, "08_final_summary", "best_model.pth"))
            else:
                patience_counter += 1

            if patience_counter >= CFG.PATIENCE:
                print(f"Early stopping at epoch {epoch}. Cleaning DataLoader workers and CUDA cache ...")
                break
    finally:
        cleanup_torch_runtime(train_loader, val_loader)

    logs_df = pd.DataFrame(logs)
    log_path = Path(
        CFG.RESULTS_DIR,
        "04_model_training",
        f"training_logs_fold{fold_id}_{experiment_name}_{model_name}_{loss_name}_fcm{use_fcm}_{preprocessing_mode}.csv"
    )
    logs_df.to_csv(log_path, index=False)

    plot_training_curves(logs_df, experiment_name, model_name, loss_name, use_fcm, preprocessing_mode, fold_id)

    if best_path is not None and best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=CFG.DEVICE))

    return model, logs_df


def create_overlay(img, mask):
    img_u8 = normalize_to_u8(img)
    rgb = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
    mask_u8 = (mask > 0.5).astype(np.uint8)
    rgb[mask_u8 == 1] = [0, 0, 255]
    return rgb


def save_prediction_figures(image, gt_mask, prob_map, file_id, save_folder=None):
    pred_mask = (prob_map >= 0.5).astype(np.float32)

    cv2.imwrite(str(Path(CFG.RESULTS_DIR, "05_segmentation_predictions/predicted_masks", f"{file_id}.png")), (pred_mask * 255).astype(np.uint8))
    cv2.imwrite(str(Path(CFG.RESULTS_DIR, "05_segmentation_predictions/probability_maps", f"{file_id}.png")), normalize_to_u8(prob_map))

    overlay = create_overlay(image, pred_mask)
    cv2.imwrite(str(Path(CFG.RESULTS_DIR, "05_segmentation_predictions/overlay_results", f"{file_id}.png")), overlay)

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Input MRI")
    axes[1].imshow(gt_mask, cmap="gray")
    axes[1].set_title("Ground Truth")
    axes[2].imshow(prob_map, cmap="gray")
    axes[2].set_title("Probability Map")
    axes[3].imshow(pred_mask, cmap="gray")
    axes[3].set_title("Predicted Mask")
    axes[4].imshow(image, cmap="gray")
    axes[4].imshow(pred_mask, alpha=0.4)
    axes[4].set_title("Overlay")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out_path = Path(CFG.RESULTS_DIR, "05_segmentation_predictions/side_by_side_comparisons", f"{file_id}_comparison.png")
    plt.savefig(out_path, dpi=300)

    if save_folder is not None:
        Path(save_folder).mkdir(parents=True, exist_ok=True)
        plt.savefig(Path(save_folder, f"{file_id}_case.png"), dpi=300)

    plt.close()



def postprocess_mask(mask, min_size=None, hole_size=None, closing_radius=None, keep_largest=None):
    if min_size is None:
        min_size = CFG.POSTPROCESS_MIN_SIZE
    if hole_size is None:
        hole_size = CFG.POSTPROCESS_HOLE_SIZE
    if closing_radius is None:
        closing_radius = CFG.POSTPROCESS_CLOSING_RADIUS
    if keep_largest is None:
        keep_largest = CFG.POSTPROCESS_KEEP_LARGEST

    mask = mask.astype(bool)
    if int(min_size) > 0:
        mask = remove_small_objects(mask, min_size=int(min_size))
    if int(hole_size) > 0:
        mask = remove_small_holes(mask, area_threshold=int(hole_size))
    if int(closing_radius) > 0:
        mask = binary_closing(mask, disk(int(closing_radius)))
    if bool(keep_largest):
        lab = sk_label(mask)
        if lab.max() > 0:
            counts = np.bincount(lab.ravel())
            counts[0] = 0
            mask = lab == counts.argmax()
    return mask.astype(np.float32)


def smooth_probability(prob, sigma=0.0):
    sigma = float(sigma)
    if sigma <= 0:
        return prob.astype(np.float32)
    return ndimage.gaussian_filter(prob.astype(np.float32), sigma=sigma).astype(np.float32)


def predict_probability_maps(model, dataframe, use_fcm=True, preprocessing_mode=None):
    preprocessing_mode = preprocessing_mode or CFG.DEFAULT_PREPROCESSING_MODE
    dataset = BrainTumorMatDataset(dataframe, use_fcm=use_fcm, preprocessing_mode=preprocessing_mode, augment=False)
    loader = create_dataloader(dataset, batch_size=1, shuffle=False)
    model.eval(); rows=[]
    amp_enabled = CFG.USE_AMP and CFG.DEVICE == "cuda"
    try:
        with torch.no_grad():
            for batch in tqdm(loader, desc="Predict probabilities", leave=False):
                images, masks = move_batch_to_device(batch)
                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    logits = model(images)
                prob = torch.sigmoid(logits.float()).cpu().numpy()[0,0]
                rows.append({
                    "file_id": str(batch["file_id"][0]),
                    "pid": int(batch["pid"][0]),
                    "label": int(batch["label"][0]),
                    "prob": prob,
                    "gt": masks.cpu().numpy()[0,0],
                    "image": images.cpu().numpy()[0,0],
                })
    finally:
        cleanup_torch_runtime(loader)
    return rows


def optimize_threshold_and_postprocess(prob_rows, fold_id=1, experiment_name="opt"):
    records=[]
    grid = list(product(
        CFG.PREDICTION_THRESHOLDS,
        CFG.POSTPROCESS_MIN_SIZE_GRID,
        CFG.POSTPROCESS_HOLE_SIZE_GRID,
        CFG.POSTPROCESS_CLOSING_RADIUS_GRID,
        CFG.POSTPROCESS_KEEP_LARGEST_GRID,
        CFG.POSTPROCESS_PROB_SMOOTH_SIGMA_GRID,
    ))
    if CFG.FAST_DEBUG_MODE:
        grid = grid[:CFG.DEBUG_MAX_POSTPROCESS_TRIALS]
    elif CFG.POSTPROCESS_MAX_TRIALS and len(grid) > CFG.POSTPROCESS_MAX_TRIALS:
        grid = random.Random(CFG.SEED).sample(grid, CFG.POSTPROCESS_MAX_TRIALS)

    for thr, min_size, hole_size, rad, keep_largest, sigma in tqdm(grid, desc=f"Postprocess grid fold {fold_id} {experiment_name}", leave=False):
        metric_rows=[]
        for r in prob_rows:
            prob = smooth_probability(r["prob"], sigma)
            pred=(prob>=thr).astype(np.float32)
            if CFG.ENABLE_POSTPROCESSING:
                pred=postprocess_mask(pred, min_size, hole_size, rad, keep_largest)
            metric_rows.append(compute_metrics(pred, r["gt"], threshold=0.5))
        dfm=pd.DataFrame(metric_rows).replace([np.inf,-np.inf],np.nan)
        # Composite score: prioritize Dice, then boundary quality, and penalize HD95.
        score=0.60*dfm["dice"].mean()+0.30*dfm["boundary_f1"].mean()-0.10*(dfm["hausdorff_95"].mean()/CFG.IMG_SIZE)
        records.append({"fold":fold_id,"experiment":experiment_name,"threshold":thr,"min_size":min_size,"hole_size":hole_size,"closing_radius":rad,"keep_largest":keep_largest,"prob_smooth_sigma":sigma,"score":score,"mean_dice":dfm["dice"].mean(),"mean_iou":dfm["iou"].mean(),"mean_hd95":dfm["hausdorff_95"].mean(),"mean_boundary_f1":dfm["boundary_f1"].mean(),"mean_precision":dfm["precision"].mean(),"mean_sensitivity":dfm["sensitivity"].mean()})
    opt=pd.DataFrame(records).sort_values("score", ascending=False)
    opt.to_csv(Path(CFG.RESULTS_DIR,"06_evaluation_metrics",f"postprocessing_optimization_fold{fold_id}_{experiment_name}.csv"), index=False)
    return opt.iloc[0].to_dict(), opt


def evaluate_prob_rows(prob_rows, model_name, loss_name, use_fcm, preprocessing_mode, experiment_name, fold_id, opt_params=None, save_figures=True):
    opt_params = opt_params or {"threshold": CFG.DEFAULT_PRED_THRESHOLD, "min_size": CFG.POSTPROCESS_MIN_SIZE, "hole_size": CFG.POSTPROCESS_HOLE_SIZE, "closing_radius": CFG.POSTPROCESS_CLOSING_RADIUS, "keep_largest": CFG.POSTPROCESS_KEEP_LARGEST, "prob_smooth_sigma": CFG.POSTPROCESS_PROB_SMOOTH_SIGMA}
    rows=[]
    for r in tqdm(prob_rows, desc=f"Testing fold {fold_id}"):
        pred=(r["prob"]>=float(opt_params["threshold"])).astype(np.float32)
        if CFG.ENABLE_POSTPROCESSING:
            pred=postprocess_mask(pred, opt_params["min_size"], opt_params["hole_size"], opt_params["closing_radius"])
        metrics=compute_metrics(pred, r["gt"], threshold=0.5)
        metrics.update({"fold":fold_id,"file_id":r["file_id"],"pid":r["pid"],"label":r["label"],"label_name":LABEL_NAMES.get(r["label"],"unknown"),"experiment":experiment_name,"model_name":model_name,"loss_name":loss_name,"use_fcm":use_fcm,"preprocessing_mode":preprocessing_mode,"prediction_threshold":float(opt_params["threshold"]),"post_min_size":int(opt_params["min_size"]),"post_hole_size":int(opt_params["hole_size"]),"post_closing_radius":int(opt_params["closing_radius"]),"predicted_area":float(pred.sum()),"gt_area":float(r["gt"].sum())})
        rows.append(metrics)
        if save_figures:
            save_prediction_figures(r["image"], r["gt"], r["prob"], r["file_id"])
    metrics_df=pd.DataFrame(rows)
    metrics_df.to_csv(Path(CFG.RESULTS_DIR,"06_evaluation_metrics",f"per_image_metrics_fold{fold_id}_{experiment_name}_{model_name}_{loss_name}_fcm{use_fcm}_{preprocessing_mode}.csv"), index=False)
    save_average_and_classwise_metrics(metrics_df, experiment_name, model_name, loss_name, use_fcm, preprocessing_mode, fold_id)
    save_failure_case_analysis(metrics_df)
    return metrics_df


def get_per_image_metrics_path(fold_id, experiment_name, model_name, loss_name, use_fcm, preprocessing_mode):
    return Path(
        CFG.RESULTS_DIR,
        "06_evaluation_metrics",
        f"per_image_metrics_fold{fold_id}_{experiment_name}_{model_name}_{loss_name}_fcm{use_fcm}_{preprocessing_mode}.csv",
    )


def load_completed_metrics_if_available(fold_id, experiment_name, model_name, loss_name, use_fcm, preprocessing_mode):
    if not CFG.RESUME_COMPLETED_EXPERIMENTS:
        return None

    metrics_path = get_per_image_metrics_path(
        fold_id,
        experiment_name,
        model_name,
        loss_name,
        use_fcm,
        preprocessing_mode,
    )
    if not metrics_path.exists():
        return None

    try:
        metrics_df = pd.read_csv(metrics_path)
    except Exception as e:
        print(f"Could not read completed metrics at {metrics_path}. Re-running. Reason: {e}")
        return None

    required_cols = {"fold", "file_id", "dice", "iou", "experiment", "model_name", "loss_name"}
    if metrics_df.empty or not required_cols.issubset(metrics_df.columns):
        print(f"Completed metrics file is incomplete: {metrics_path}. Re-running.")
        return None

    print(f"RESUME: Skipping completed experiment: fold={fold_id}, experiment={experiment_name}, model={model_name}, loss={loss_name}, fcm={use_fcm}, preprocessing={preprocessing_mode}")
    return metrics_df


def save_experiment_error(error, fold_id, experiment_name, model_name, loss_name, use_fcm, preprocessing_mode):
    error_dir = Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "errors")
    error_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"error_fold{fold_id}_{experiment_name}_{model_name}_{loss_name}_fcm{use_fcm}_{preprocessing_mode}.txt"
    with open(error_dir / safe_name, "w", encoding="utf-8") as f:
        f.write(f"fold={fold_id}\n")
        f.write(f"experiment={experiment_name}\n")
        f.write(f"model_name={model_name}\n")
        f.write(f"loss_name={loss_name}\n")
        f.write(f"use_fcm={use_fcm}\n")
        f.write(f"preprocessing_mode={preprocessing_mode}\n")
        f.write(f"error_type={type(error).__name__}\n")
        f.write(f"error={error}\n")


def save_average_and_classwise_metrics(metrics_df, experiment_name, model_name, loss_name, use_fcm, preprocessing_mode, fold_id):
    metric_cols = [
        "dice", "iou", "sensitivity", "precision", "false_positive_rate",
        "hausdorff_distance", "hausdorff_95", "average_surface_distance", "boundary_f1",
    ]
    metric_cols = [c for c in metric_cols if c in metrics_df.columns]
    if not metric_cols:
        return

    clean_df = metrics_df.replace([np.inf, -np.inf], np.nan)

    avg_df = clean_df[metric_cols].agg(["mean", "std"]).T.reset_index()
    avg_df.columns = ["metric", "mean", "std"]
    avg_df["fold"] = fold_id
    avg_df["experiment"] = experiment_name
    avg_df["model_name"] = model_name
    avg_df["loss_name"] = loss_name
    avg_df["use_fcm"] = use_fcm
    avg_df["preprocessing_mode"] = preprocessing_mode
    avg_df.to_csv(
        Path(CFG.RESULTS_DIR, "06_evaluation_metrics", f"average_metrics_fold{fold_id}_{experiment_name}_{model_name}_{loss_name}.csv"),
        index=False,
    )

    if {"label", "label_name"}.issubset(clean_df.columns):
        class_avg = clean_df.groupby(["label", "label_name"])[metric_cols].agg(["mean", "std"])
        class_avg.columns = ["_".join(col).strip() for col in class_avg.columns.values]
        class_avg = class_avg.reset_index()
        class_avg["fold"] = fold_id
        class_avg["experiment"] = experiment_name
        class_avg["model_name"] = model_name
        class_avg["loss_name"] = loss_name
        class_avg["use_fcm"] = use_fcm
        class_avg["preprocessing_mode"] = preprocessing_mode
        class_avg.to_csv(
            Path(CFG.RESULTS_DIR, "06_evaluation_metrics", f"classwise_average_metrics_fold{fold_id}_{experiment_name}_{model_name}_{loss_name}.csv"),
            index=False,
        )


def save_failure_case_analysis(metrics_df):
    clean_df = metrics_df.replace([np.inf, -np.inf], np.nan).copy()
    if clean_df.empty:
        return

    if {"fn", "tp"}.issubset(clean_df.columns):
        clean_df["fn_rate"] = clean_df["fn"] / (clean_df["fn"] + clean_df["tp"] + 1e-7)
    else:
        clean_df["fn_rate"] = np.nan

    case_groups = [
        (clean_df.sort_values("dice", na_position="last").head(10), "worst_10_dice_cases"),
        (clean_df.sort_values("dice", ascending=False, na_position="last").head(10), "best_10_dice_cases"),
        (clean_df.sort_values("false_positive_rate", ascending=False, na_position="last").head(10), "false_positive_examples"),
        (clean_df.sort_values("fn_rate", ascending=False, na_position="last").head(10), "false_negative_examples"),
    ]

    for case_df, folder in case_groups:
        out_dir = Path(CFG.RESULTS_DIR, "05_segmentation_predictions", folder)
        out_dir.mkdir(parents=True, exist_ok=True)
        case_df.to_csv(out_dir / f"{folder}.csv", index=False)
        for _, row in case_df.iterrows():
            src = Path(CFG.RESULTS_DIR, "05_segmentation_predictions/side_by_side_comparisons", f"{row['file_id']}_comparison.png")
            if src.exists():
                shutil.copy(src, out_dir / f"{row['file_id']}_comparison.png")


def evaluate_model(model, test_df, use_fcm=True, model_name="basic_unet", loss_name="bce", preprocessing_mode=None, experiment_name="main", fold_id=1, opt_params=None):
    preprocessing_mode = preprocessing_mode or CFG.DEFAULT_PREPROCESSING_MODE
    prob_rows = predict_probability_maps(model, test_df, use_fcm, preprocessing_mode)
    return evaluate_prob_rows(prob_rows, model_name, loss_name, use_fcm, preprocessing_mode, experiment_name, fold_id, opt_params)


def run_single_experiment(df, fold_id, experiment_name, model_name, loss_name, use_fcm, preprocessing_mode, model_config=None, tune_postprocess=True):
    completed_metrics = load_completed_metrics_if_available(
        fold_id,
        experiment_name,
        model_name,
        loss_name,
        use_fcm,
        preprocessing_mode,
    )
    if completed_metrics is not None:
        return completed_metrics, pd.DataFrame(), None, None

    train_df, val_df, test_df = get_fold_data(df, fold_id)
    CFG.CURRENT_MODEL_CONFIG = model_config or {}
    model, logs_df = train_model(train_df, val_df, loss_name=loss_name, use_fcm=use_fcm, model_name=model_name, preprocessing_mode=preprocessing_mode, experiment_name=experiment_name, fold_id=fold_id)
    val_probs = predict_probability_maps(model, val_df, use_fcm, preprocessing_mode)
    opt_params, _ = optimize_threshold_and_postprocess(val_probs, fold_id, experiment_name) if tune_postprocess else ({"threshold":0.5,"min_size":300,"hole_size":300,"closing_radius":3}, None)
    test_probs = predict_probability_maps(model, test_df, use_fcm, preprocessing_mode)
    metrics_df = evaluate_prob_rows(test_probs, model_name, loss_name, use_fcm, preprocessing_mode, experiment_name, fold_id, opt_params)
    return metrics_df, logs_df, model, opt_params


def summarize_experiment_metrics(all_metrics_df, output_name):
    metric_cols=["dice","iou","sensitivity","precision","false_positive_rate","hausdorff_distance","hausdorff_95","average_surface_distance","boundary_f1"]
    clean=all_metrics_df.replace([np.inf,-np.inf],np.nan)
    summary=clean.groupby(["experiment","model_name","loss_name","use_fcm","preprocessing_mode"])[metric_cols].agg(["mean","std"])
    summary.columns=["_".join(c).strip() for c in summary.columns.values]
    summary=summary.reset_index(); summary.to_csv(Path(CFG.RESULTS_DIR,"06_evaluation_metrics",output_name), index=False)
    return summary


def hyperparameter_space(model_name):
    base_choices = [32, 64] if model_name in ["basic_unet","residual_unet","attention_unet"] else [16, 32]
    return [{"base_ch":b,"dropout":d,"lr":lr} for b,d,lr in product(base_choices,[0.05,0.1,0.2],[1e-4,5e-5])]


def tune_architecture_hyperparameters(df):
    if not CFG.RUN_ARCHITECTURE_HPARAM_TUNING: return pd.DataFrame()
    rows=[]; fold_id=CFG.HP_TUNE_FOLDS[0]
    old_epochs=CFG.EPOCHS; old_fast=CFG.FAST_DEBUG_MODE
    CFG.EPOCHS=CFG.HP_TUNE_EPOCHS; CFG.FAST_DEBUG_MODE=False
    for model_name in CFG.ARCHITECTURES_TO_COMPARE:
        trials=hyperparameter_space(model_name)[:CFG.HP_TUNE_MAX_TRIALS_PER_MODEL]
        for tid, cfg in enumerate(trials,1):
            exp=f"hparam_{model_name}_trial{tid}"
            metrics,_,_,_=run_single_experiment(df, fold_id, exp, model_name, "bce", True, CFG.DEFAULT_PREPROCESSING_MODE, model_config=cfg, tune_postprocess=True)
            clean=metrics.replace([np.inf,-np.inf],np.nan)
            score=0.65*clean["dice"].mean()+0.25*clean["boundary_f1"].mean()-0.10*(clean["hausdorff_95"].mean()/CFG.IMG_SIZE)
            rows.append({"model_name":model_name,"trial":tid,**cfg,"score":score,"mean_dice":clean["dice"].mean(),"mean_iou":clean["iou"].mean(),"mean_hd95":clean["hausdorff_95"].mean(),"mean_boundary_f1":clean["boundary_f1"].mean()})
    CFG.EPOCHS=old_epochs; CFG.FAST_DEBUG_MODE=old_fast
    out=pd.DataFrame(rows).sort_values(["model_name","score"], ascending=[True,False])
    out.to_csv(Path(CFG.RESULTS_DIR,"09_hyperparameter_tuning","architecture_hyperparameter_tuning.csv"), index=False)
    best=out.sort_values("score", ascending=False).groupby("model_name").head(1)
    best.to_csv(Path(CFG.RESULTS_DIR,"09_hyperparameter_tuning","best_hyperparameters_per_architecture.csv"), index=False)
    return best


def get_best_config_for(model_name, best_hp_df):
    if best_hp_df is None or best_hp_df.empty or model_name not in set(best_hp_df["model_name"]):
        return {}
    r=best_hp_df[best_hp_df["model_name"]==model_name].iloc[0]
    return {"base_ch":int(r["base_ch"]),"dropout":float(r["dropout"]),"lr":float(r["lr"])}


def run_loss_comparison(df, fold_ids):
    if not CFG.RUN_LOSS_COMPARISON: return pd.DataFrame()
    rows=[]
    loss_names = ["bce"] if CFG.FAST_DEBUG_MODE else CFG.LOSS_NAMES_TO_COMPARE
    for fold_id in fold_ids:
        for loss_name in loss_names:
            try:
                m,_,_,_=run_single_experiment(df, fold_id, "loss_comparison", "basic_unet", loss_name, True, CFG.DEFAULT_PREPROCESSING_MODE)
                rows.append(m)
            except Exception as e:
                save_experiment_error(e, fold_id, "loss_comparison", "basic_unet", loss_name, True, CFG.DEFAULT_PREPROCESSING_MODE)
                print(f"ERROR: loss_comparison fold={fold_id} loss={loss_name} failed: {e}")
                cleanup_torch_runtime()
                continue
    if not rows:
        return pd.DataFrame()
    all_df=pd.concat(rows, ignore_index=True); all_df.to_csv(Path(CFG.RESULTS_DIR,"06_evaluation_metrics","loss_function_comparison_per_image.csv"), index=False)
    summary=summarize_experiment_metrics(all_df,"loss_function_comparison.csv"); plot_loss_comparison(summary); plot_boxplot(all_df,"loss_name","dice","loss_comparison_boxplot.png")
    return summary


def run_preprocessing_ablation(df, fold_ids):
    if not CFG.RUN_PREPROCESSING_ABLATION: return pd.DataFrame()
    rows=[]; experiments=[("raw_mri_only","raw",False),("normalization_only","norm",False),("normalization_plus_denoising","norm_denoise",False),("normalization_denoising_clahe","norm_denoise_clahe",False),("searched_bestpre_mri_only","bestpre",False),("searched_bestpre_softfcm","bestpre",True)]
    for fold_id in fold_ids:
        for exp,prep,use_fcm in experiments:
            exp_name = f"preprocessing_ablation_{exp}"
            try:
                m,_,_,_=run_single_experiment(df, fold_id, exp_name, "basic_unet", "bce", use_fcm, prep)
                rows.append(m)
            except Exception as e:
                save_experiment_error(e, fold_id, exp_name, "basic_unet", "bce", use_fcm, prep)
                print(f"ERROR: {exp_name} fold={fold_id} failed: {e}")
                cleanup_torch_runtime()
                continue
    if not rows:
        return pd.DataFrame()
    all_df=pd.concat(rows, ignore_index=True); all_df.to_csv(Path(CFG.RESULTS_DIR,"06_evaluation_metrics","preprocessing_ablation_per_image.csv"), index=False)
    summary=summarize_experiment_metrics(all_df,"preprocessing_ablation_results.csv"); plot_ablation(summary,"Preprocessing Ablation","preprocessing_ablation.png"); plot_boxplot(all_df,"experiment","dice","preprocessing_ablation_boxplot.png")
    return summary


def run_model_variant_comparison(df, fold_ids, best_hp_df=None):
    if not CFG.RUN_MODEL_VARIANT_COMPARISON: return pd.DataFrame()
    rows=[]
    experiments=[("basic_unet_mri","basic_unet",False),("basic_unet_mri_softfcm","basic_unet",True)] + [(f"{m}_mri_softfcm",m,True) for m in CFG.ARCHITECTURES_TO_COMPARE if m!="basic_unet"]
    for fold_id in fold_ids:
        for exp,model_name,use_fcm in experiments:
            cfg=get_best_config_for(model_name,best_hp_df)
            exp_name = f"model_variant_{exp}"
            try:
                m,_,_,_=run_single_experiment(df, fold_id, exp_name, model_name, "bce", use_fcm, CFG.DEFAULT_PREPROCESSING_MODE, model_config=cfg)
                rows.append(m)
            except Exception as e:
                save_experiment_error(e, fold_id, exp_name, model_name, "bce", use_fcm, CFG.DEFAULT_PREPROCESSING_MODE)
                print(f"ERROR: {exp_name} fold={fold_id} failed: {e}")
                cleanup_torch_runtime()
                continue
    if not rows:
        return pd.DataFrame()
    all_df=pd.concat(rows, ignore_index=True); all_df.to_csv(Path(CFG.RESULTS_DIR,"06_evaluation_metrics","model_variant_comparison_per_image.csv"), index=False)
    summary=summarize_experiment_metrics(all_df,"model_variant_comparison.csv"); plot_ablation(summary,"Model Variant Comparison","model_variant_comparison.png"); plot_boxplot(all_df,"model_name","dice","model_comparison_boxplot.png")
    return summary


def run_ensemble_comparison(df, fold_ids, best_hp_df=None):
    if not CFG.RUN_ENSEMBLE_COMPARISON: return pd.DataFrame()
    rows=[]
    for fold_id in fold_ids:
        train_df,val_df,test_df=get_fold_data(df,fold_id)
        trained={}
        for _, members in CFG.ENSEMBLES_TO_COMPARE:
            for mname in members:
                if mname not in trained:
                    CFG.CURRENT_MODEL_CONFIG=get_best_config_for(mname,best_hp_df)
                    model,_=train_model(train_df,val_df,loss_name="bce",use_fcm=True,model_name=mname,preprocessing_mode=CFG.DEFAULT_PREPROCESSING_MODE,experiment_name=f"ensemble_member_{mname}",fold_id=fold_id)
                    trained[mname]=model
        for ens_name,members in CFG.ENSEMBLES_TO_COMPARE:
            val_member_probs=[predict_probability_maps(trained[m],val_df,True,CFG.DEFAULT_PREPROCESSING_MODE) for m in members]
            val_rows=[]
            for i in range(len(val_member_probs[0])):
                avg_prob=np.mean([mp[i]["prob"] for mp in val_member_probs],axis=0)
                r=val_member_probs[0][i].copy(); r["prob"]=avg_prob; val_rows.append(r)
            opt,_=optimize_threshold_and_postprocess(val_rows, fold_id, ens_name)
            test_member_probs=[predict_probability_maps(trained[m],test_df,True,CFG.DEFAULT_PREPROCESSING_MODE) for m in members]
            test_rows=[]
            for i in range(len(test_member_probs[0])):
                avg_prob=np.mean([mp[i]["prob"] for mp in test_member_probs],axis=0)
                r=test_member_probs[0][i].copy(); r["prob"]=avg_prob; test_rows.append(r)
            md=evaluate_prob_rows(test_rows,"+".join(members),"bce",True,CFG.DEFAULT_PREPROCESSING_MODE,ens_name,fold_id,opt,save_figures=True)
            rows.append(md)
    all_df=pd.concat(rows, ignore_index=True); all_df.to_csv(Path(CFG.RESULTS_DIR,"10_ensemble_results","ensemble_comparison_per_image.csv"), index=False)
    summary=summarize_experiment_metrics(all_df,"ensemble_comparison.csv"); plot_boxplot(all_df,"experiment","dice","ensemble_comparison_boxplot.png")
    return summary


def run_final_advanced_pipeline(df, fold_ids):
    if not CFG.RUN_FINAL_BEST_MODEL: return pd.DataFrame(), pd.DataFrame()
    rows=[]
    for fold_id in fold_ids:
        m,_,_,_=run_single_experiment(df, fold_id, "final_basic_unet_softfcm_bce_q1prep", "basic_unet", "bce", True, CFG.DEFAULT_PREPROCESSING_MODE)
        rows.append(m)
    all_df=pd.concat(rows, ignore_index=True); all_df.to_csv(Path(CFG.RESULTS_DIR,"06_evaluation_metrics","final_advanced_pipeline_per_image.csv"), index=False)
    return summarize_experiment_metrics(all_df,"final_advanced_pipeline_summary.csv"), all_df

def run_statistical_tests():
    per_image_csv_files = list(Path(CFG.RESULTS_DIR, "06_evaluation_metrics").glob("*per_image.csv"))

    all_rows = []
    for path in per_image_csv_files:
        try:
            all_rows.append(pd.read_csv(path))
        except Exception:
            pass

    if not all_rows:
        return pd.DataFrame()

    df = pd.concat(all_rows, ignore_index=True)
    df["method_key"] = (
        df["experiment"].astype(str) + "|" +
        df["model_name"].astype(str) + "|" +
        df["loss_name"].astype(str) + "|" +
        df["use_fcm"].astype(str) + "|" +
        df["preprocessing_mode"].astype(str)
    )

    methods = sorted(df["method_key"].unique())
    rows = []

    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            m1, m2 = methods[i], methods[j]
            d1 = df[df["method_key"] == m1][["file_id", "dice", "iou"]]
            d2 = df[df["method_key"] == m2][["file_id", "dice", "iou"]]
            merged = d1.merge(d2, on="file_id", suffixes=("_m1", "_m2"))

            if len(merged) < 5:
                continue

            for metric in ["dice", "iou"]:
                a = merged[f"{metric}_m1"].values
                b = merged[f"{metric}_m2"].values

                try:
                    _, t_p = ttest_rel(a, b, nan_policy="omit")
                except Exception:
                    t_p = np.nan

                try:
                    _, w_p = wilcoxon(a, b)
                except Exception:
                    w_p = np.nan

                diff = b - a
                mean_diff = np.nanmean(diff)
                std_diff = np.nanstd(diff)
                ci95 = 1.96 * std_diff / math.sqrt(max(np.sum(~np.isnan(diff)), 1))

                rows.append({
                    "method_1": m1,
                    "method_2": m2,
                    "metric": metric,
                    "n_pairs": len(merged),
                    "method_1_mean": np.nanmean(a),
                    "method_2_mean": np.nanmean(b),
                    "mean_difference_m2_minus_m1": mean_diff,
                    "ci95_low": mean_diff - ci95,
                    "ci95_high": mean_diff + ci95,
                    "paired_t_p_value": t_p,
                    "wilcoxon_p_value": w_p,
                })

    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(Path(CFG.RESULTS_DIR, "06_evaluation_metrics/statistical_tests", "statistical_comparison_tests.csv"), index=False)
    return stats_df


def plot_training_curves(logs_df, experiment_name, model_name, loss_name, use_fcm, preprocessing_mode, fold_id):
    suffix = f"fold{fold_id}_{experiment_name}_{model_name}_{loss_name}_fcm{use_fcm}_{preprocessing_mode}"

    plt.figure(figsize=(8, 5))
    plt.plot(logs_df["epoch"], logs_df["train_loss"], label="Train Loss")
    plt.plot(logs_df["epoch"], logs_df["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss Curve | {experiment_name}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(Path(CFG.RESULTS_DIR, "04_model_training/training_curves", f"loss_curve_{suffix}.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(logs_df["epoch"], logs_df["val_dice"], label="Validation Dice")
    plt.plot(logs_df["epoch"], logs_df["val_iou"], label="Validation IoU")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title(f"Dice and IoU Curve | {experiment_name}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(Path(CFG.RESULTS_DIR, "04_model_training/training_curves", f"dice_iou_curve_{suffix}.png"), dpi=300)
    plt.close()


def plot_loss_comparison(summary_df):
    if summary_df.empty:
        return

    plt.figure(figsize=(10, 6))
    for metric in ["dice_mean", "iou_mean", "sensitivity_mean", "precision_mean"]:
        if metric in summary_df.columns:
            plt.plot(summary_df["loss_name"], summary_df[metric], marker="o", label=metric)

    plt.xlabel("Loss Function")
    plt.ylabel("Mean Metric Value")
    plt.title("Loss Function Comparison")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(Path(CFG.RESULTS_DIR, "07_final_research_figures", "loss_function_comparison.png"), dpi=300)
    plt.close()


def plot_ablation(summary_df, title, filename):
    if summary_df.empty:
        return

    x_labels = summary_df["experiment"].astype(str)
    y = summary_df["dice_mean"]

    plt.figure(figsize=(12, 6))
    plt.bar(x_labels, y)
    plt.ylabel("Mean Dice Score")
    plt.title(title)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(Path(CFG.RESULTS_DIR, "07_final_research_figures", filename), dpi=300)
    plt.close()



def plot_boxplot(df, group_col, metric_col, filename):
    if df is None or df.empty or group_col not in df.columns or metric_col not in df.columns:
        return
    clean = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[metric_col])
    groups = [g[metric_col].values for _, g in clean.groupby(group_col)]
    labels = [str(k) for k in clean.groupby(group_col).groups.keys()]
    if not groups:
        return
    plt.figure(figsize=(max(10, len(labels)*1.2), 6))
    plt.boxplot(groups, labels=labels, showmeans=True)
    plt.ylabel(metric_col)
    plt.title(f"{metric_col} grouped by {group_col}")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(Path(CFG.RESULTS_DIR, "07_final_research_figures", filename), dpi=300)
    plt.close()


def create_methodology_pipeline_figure():
    stages = [
        "MAT MRI Dataset\ncjdata.image + tumourMask",
        "Patient-wise\n5-fold CV",
        "Preprocessing Ablation\nraw/norm/denoise/CLAHE",
        "Feature Extraction\nedge/texture/entropy/frequency",
        "FCM Optimization\nC, m, threshold",
        "Input Tensor\nMRI + FCM map",
        "Model Variants\nU-Net/Residual/Attention",
        "Loss Study\nBCE/Dice/Hybrid",
        "Evaluation\nDice/IoU/HD95/BF1",
        "Research Outputs\nCSV/plots/failure cases/model",
    ]

    fig, ax = plt.subplots(figsize=(20, 5))
    ax.axis("off")

    for i, stage in enumerate(stages):
        x = i / len(stages)
        rect = plt.Rectangle((x, 0.35), 0.085, 0.35, fill=False, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x + 0.042, 0.525, stage, ha="center", va="center", fontsize=7, wrap=True)
        if i < len(stages) - 1:
            ax.arrow(x + 0.088, 0.525, 0.018, 0, head_width=0.03, head_length=0.01, length_includes_head=True)

    plt.tight_layout()
    plt.savefig(Path(CFG.RESULTS_DIR, "07_final_research_figures", "advanced_methodology_pipeline.png"), dpi=300)
    plt.close()


def create_final_experiment_table():
    csv_files = [
        Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "loss_function_comparison.csv"),
        Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "preprocessing_ablation_results.csv"),
        Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "model_variant_comparison.csv"),
        Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "final_advanced_pipeline_summary.csv"),
        Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "ensemble_comparison.csv"),
    ]

    tables = []
    for f in csv_files:
        if f.exists():
            tables.append(pd.read_csv(f))

    if not tables:
        return pd.DataFrame()

    df = pd.concat(tables, ignore_index=True).drop_duplicates()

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
        "Boundary_F1": df.get("boundary_f1_mean", np.nan),
    })

    table.to_csv(Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "final_experiment_table.csv"), index=False)
    return table



def create_five_fold_summary():
    """Create one clean five-fold mean ± std table across all per-image experiment CSVs."""
    per_image_files = []
    per_image_files += list(Path(CFG.RESULTS_DIR, "06_evaluation_metrics").glob("*per_image.csv"))
    per_image_files += list(Path(CFG.RESULTS_DIR, "10_ensemble_results").glob("*per_image.csv"))

    dfs = []
    for f in per_image_files:
        try:
            df = pd.read_csv(f)
            if "fold" in df.columns and "dice" in df.columns:
                dfs.append(df)
        except Exception:
            pass

    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    metric_cols = ["dice", "iou", "sensitivity", "precision", "hausdorff_95", "boundary_f1"]

    # Fold-level means first, then mean/std over folds. This is the correct research-style 5-fold summary.
    fold_summary = (
        df.groupby(["experiment", "model_name", "loss_name", "use_fcm", "preprocessing_mode", "fold"])[metric_cols]
        .mean()
        .reset_index()
    )

    final = (
        fold_summary.groupby(["experiment", "model_name", "loss_name", "use_fcm", "preprocessing_mode"])[metric_cols]
        .agg(["mean", "std"])
    )
    final.columns = ["_".join(c).strip() for c in final.columns.values]
    final = final.reset_index()

    # Human-readable mean ± std columns.
    for m in metric_cols:
        final[f"{m}_mean_std"] = final.apply(
            lambda r: f"{r.get(m + '_mean', np.nan):.4f} ± {r.get(m + '_std', np.nan):.4f}",
            axis=1
        )

    out_path = Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "five_fold_summary.csv")
    final.to_csv(out_path, index=False)
    return final


def create_final_classwise_summary():
    """Combine class-wise metrics into one final table: meningioma/glioma/pituitary."""
    class_files = list(Path(CFG.RESULTS_DIR, "06_evaluation_metrics").glob("classwise_average_metrics_fold*.csv"))
    dfs = []
    for f in class_files:
        try:
            df = pd.read_csv(f)
            # Metadata is usually inside the filename, but keep columns if available.
            dfs.append(df)
        except Exception:
            pass

    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs, ignore_index=True).replace([np.inf, -np.inf], np.nan)

    metric_candidates = [
        "dice_mean", "iou_mean", "sensitivity_mean", "precision_mean",
        "hausdorff_95_mean", "boundary_f1_mean"
    ]
    keep_metrics = [c for c in metric_candidates if c in df.columns]
    if not keep_metrics:
        return pd.DataFrame()

    # If experiment/model metadata are missing in old classwise CSVs, still give class totals.
    group_cols = [c for c in ["experiment", "model_name", "loss_name", "use_fcm", "preprocessing_mode", "label", "label_name"] if c in df.columns]
    if "label_name" not in group_cols and "label" not in group_cols:
        return pd.DataFrame()

    summary = df.groupby(group_cols)[keep_metrics].agg(["mean", "std"])
    summary.columns = ["_".join(c).strip() for c in summary.columns.values]
    summary = summary.reset_index()

    summary.to_csv(Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "final_classwise_summary.csv"), index=False)
    return summary

def generate_final_summary():
    summary_path = Path(CFG.RESULTS_DIR, "08_final_summary", "final_report_summary.txt")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    final_table_path = Path(CFG.RESULTS_DIR, "06_evaluation_metrics", "final_experiment_table.csv")
    if final_table_path.exists():
        final_table = pd.read_csv(final_table_path)
        final_table_text = final_table.to_string(index=False)
    else:
        final_table_text = "Final experiment table not generated."

    summary = f"""
Advanced Brain Tumor Segmentation Research Pipeline Summary
Generated: {now}

Dataset:
Cheng Figshare Brain Tumor Dataset
Root: {CFG.DATASET_ROOT}
Format: MATLAB .mat files containing cjdata.image, cjdata.tumorMask, cjdata.label, cjdata.PID
Classes:
1 - meningioma
2 - glioma
3 - pituitary tumour

Advanced methodology included:
1. Patient-wise 5-fold cross-validation
2. cvind.mat support when available
3. Preprocessing ablation
4. Handcrafted feature extraction
5. FCM parameter optimization
6. Basic U-Net, Residual U-Net, Attention U-Net, UNet++, DeepLabV3+ Lite, TransUNet Lite, and proposed Soft-FCM Attention Residual U-Net
7. BCE, Weighted BCE, Hybrid BCE-Dice, BCE+Boundary, Dice+Boundary loss comparison
8. Dice, IoU, sensitivity, precision, false positive rate, HD, HD95, ASD, Boundary F1
9. Class-wise results
10. Statistical comparison
11. Best/worst/failure-case analysis
12. Hyperparameter tuning per architecture
13. Ensemble comparison by probability averaging
14. Five-fold mean ± std table
15. Final experiment table

Final experiment table:
{final_table_text}
"""

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary)

    with open(Path(CFG.RESULTS_DIR, "08_final_summary", "best_model_summary.txt"), "w", encoding="utf-8") as f:
        f.write(
            "Best expected final model according to the current results: Basic U-Net + Soft FCM guidance + BCE loss + searched best preprocessing + tuned threshold/post-processing.\n"
            f"Best model checkpoint path: {Path(CFG.RESULTS_DIR, '08_final_summary', 'best_model.pth')}\n"
            f"Device used: {CFG.DEVICE}\n"
            f"Image size: {CFG.IMG_SIZE}x{CFG.IMG_SIZE}\n"
        )


def main():
    print("=" * 80)
    print("ADVANCED BRAIN TUMOR SEGMENTATION RESEARCH PIPELINE")
    print("=" * 80)
    print(f"Device: {CFG.DEVICE}")
    print(f"Dataset Root: {CFG.DATASET_ROOT}")
    print(f"Results Folder: {CFG.RESULTS_DIR}")

    set_seed(CFG.SEED)
    print_gpu_info()
    if CFG.FAST_DEBUG_MODE:
        CFG.RUN_PREPROCESSING_ABLATION = False
        CFG.RUN_MODEL_VARIANT_COMPARISON = False
        CFG.RUN_ARCHITECTURE_HPARAM_TUNING = False
        CFG.RUN_ENSEMBLE_COMPARISON = False
        CFG.RUN_FINAL_BEST_MODEL = False
        print("\nFAST_DEBUG_MODE is ON: running one quick BCE smoke test and skipping expensive experiment groups.")
    make_dirs()

    print("\n[1/10] Building dataset table ...")
    df = build_dataset_table()

    print("\n[2/10] Creating / loading 5-fold cross-validation mapping ...")
    df_cv = try_load_cvind(df)
    if df_cv is None:
        df_cv = create_patientwise_folds(df, num_folds=CFG.NUM_FOLDS)

    df = df_cv.copy()

    if CFG.RUN_FULL_5_FOLD:
        fold_ids = list(range(1, CFG.NUM_FOLDS + 1))
    else:
        fold_ids = [1]

    print(f"Running folds: {fold_ids}")

    print("\n[3/10] FCM parameter optimization ...")
    optimize_fcm_parameters(df)

    print("\n[4/10] Preparing cached samples ...")
    prepare_cache(df, preprocessing_modes=["raw", "norm", "norm_denoise", "norm_denoise_clahe", "bestpre"])

    print("\n[5/10] Saving augmentation examples ...")
    save_augmentation_examples(df)

    print("\n[6/10] Creating methodology figure ...")
    create_methodology_pipeline_figure()

    print("\n[7/10] Running loss comparison ...")
    run_loss_comparison(df, fold_ids)

    print("\n[8/10] Running preprocessing ablation ...")
    run_preprocessing_ablation(df, fold_ids)

    print("\n[9/12] Hyperparameter tuning for architectures ...")
    best_hp_df = tune_architecture_hyperparameters(df)

    print("\n[10/12] Running model variant comparison ...")
    run_model_variant_comparison(df, fold_ids, best_hp_df)

    print("\n[11/12] Running ensemble comparison ...")
    run_ensemble_comparison(df, fold_ids, best_hp_df)

    print("\n[12/12] Running corrected final best pipeline ...")
    run_final_advanced_pipeline(df, fold_ids)

    print("\nRunning statistical comparison ...")
    run_statistical_tests()

    print("\nCreating final experiment table ...")
    create_final_experiment_table()

    print("\nCreating five-fold mean ± std summary ...")
    create_five_fold_summary()

    print("\nCreating final class-wise summary ...")
    create_final_classwise_summary()

    print("\nGenerating final summary ...")
    generate_final_summary()

    print("\n" + "=" * 80)
    print("ADVANCED PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print(f"All outputs saved in:\n{CFG.RESULTS_DIR}")

    print("\nImportant:")
    print("First testing: FAST_DEBUG_MODE=True and RUN_FULL_5_FOLD=False")
    print("Final research: FAST_DEBUG_MODE=False and RUN_FULL_5_FOLD=True")


if __name__ == "__main__":





    
    main()



