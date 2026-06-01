"""
Brain Tumor Dataset Loader
Dataset: Cheng et al., Figshare (https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)
Structure: 3,064 T1-weighted MRI slices from 233 patients
           - 4 ZIP archives: brainTumorDataPublic_1-766,
                             brainTumorDataPublic_767-1532,
                             brainTumorDataPublic_1533-2298,
                             brainTumorDataPublic_2299-3064
           - Each .mat file is MATLAB v7.3 (HDF5) and contains one slice
           - cvind.mat lives in the dataset root (also HDF5 format)

Note: MATLAB v7.3 files use HDF5 storage.  scipy.io.loadmat() silently
      fails on them; h5py is required.  Arrays are stored column-major
      (Fortran order) in HDF5, so every 2-D array must be transposed
      after reading.
"""

import os
import numpy as np
import h5py
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import torch


# ─────────────────────────────────────────────
# 1. Load a SINGLE .mat file
# ─────────────────────────────────────────────

def load_mat_file(filepath):
    """
    Load one MATLAB v7.3 (.mat / HDF5) file from the Figshare dataset.

    Each file contains a group 'cjdata' with datasets:
        - image       : 2D MRI slice (512×512 uint16)
        - tumorMask   : binary mask (512×512, 0/1)
        - label       : tumor type (1=meningioma, 2=glioma, 3=pituitary)
        - PID         : patient ID (stored as a 1-D array of UTF-16 code points)

    HDF5 / MATLAB v7.3 notes
    ------------------------
    * MATLAB stores arrays in column-major (Fortran) order, but HDF5 reads
      them in row-major (C) order, so every 2-D array comes out transposed.
      We call .T to restore the original (row, col) orientation.
    * Scalar fields such as 'label' are stored as 1-element arrays; use
      .flat[0] to extract the value safely regardless of shape.
    * 'PID' is encoded as UTF-16 code points (uint16).  Decode with
      np.array(...).tobytes().decode('utf-16') or chr()-join — both work.

    Returns
    -------
    image : np.ndarray  shape (512, 512), float32, range [0, 1]
    mask  : np.ndarray  shape (512, 512), uint8,   values {0, 1}
    label : int         1, 2, or 3
    pid   : str         patient ID
    """
    with h5py.File(filepath, 'r') as f:
        grp = f['cjdata']

        # 2-D arrays are transposed by HDF5 (column-major → row-major fix)
        image = grp['image'][()].T.astype(np.float32)
        mask  = grp['tumorMask'][()].T.astype(np.uint8)
        label = int(np.array(grp['label']).flat[0])

        # PID is stored as UTF-16 code points (array of uint16)
        if 'PID' in grp:
            pid_codes = np.array(grp['PID']).flatten().astype(np.uint16)
            pid = pid_codes.tobytes().decode('utf-16-le').rstrip('\x00')
        else:
            pid = 'unknown'

    # Normalize to [0, 1]
    if image.max() > 0:
        image = image / image.max()

    return image, mask, label, pid


# ─────────────────────────────────────────────
# 2. Scan dataset root and collect all .mat paths
# ─────────────────────────────────────────────

LABEL_NAMES = {1: 'meningioma', 2: 'glioma', 3: 'pituitary'}

def collect_files(dataset_root, read_labels_from_files=False):
    """
    Recursively scan the four brainTumorDataPublic_* sub-directories and
    return a list of record dicts:
        [{'path': str, 'label': int, 'label_name': str}, ...]

    Expected folder layout (MATLAB v7.3 / HDF5 version):
        dataset_root/
            brainTumorDataPublic_1-766/       ← .mat files, mixed labels
            brainTumorDataPublic_767-1532/
            brainTumorDataPublic_1533-2298/
            brainTumorDataPublic_2299-3064/
            cvind.mat

    Unlike the original layout, the label is NOT encoded in the folder name.
    By default (read_labels_from_files=False) each file is opened cheaply
    to read only the 'label' scalar from the HDF5 group, which is fast
    because h5py does lazy/partial reads.

    Parameters
    ----------
    dataset_root          : str | Path
    read_labels_from_files: bool
        True  — open every file to read the label field (accurate, ~3 k
                file-opens, typically finishes in a few seconds on SSD).
        False — same behaviour; kept as a named parameter for clarity and
                forward-compatibility if the caller wants to supply labels
                from an external manifest instead.

    Returns
    -------
    list of dicts, sorted by file path (reproduces the original global
    ordering assumed by cvind.mat).
    """
    root = Path(dataset_root)

    # Collect paths from the four numbered sub-directories only, so that
    # stray folders (e.g. a partially-extracted archive) are ignored.
    archive_dirs = sorted(
        d for d in root.iterdir()
        if d.is_dir() and d.name.startswith('brainTumorDataPublic_')
    )

    if not archive_dirs:
        raise FileNotFoundError(
            f"No 'brainTumorDataPublic_*' directories found under '{root}'. "
            "Check that the dataset archives have been extracted there."
        )

    # Gather all .mat paths across all sub-directories, sorted so that
    # the global ordering matches the cvind.mat index vector.
    all_paths = []
    for d in archive_dirs:
        all_paths.extend(sorted(d.rglob('*.mat')))

    records = []
    for mat_path in all_paths:
        # Read just the label scalar — no image data loaded yet.
        try:
            with h5py.File(str(mat_path), 'r') as f:
                label = int(np.array(f['cjdata']['label']).flat[0])
        except Exception as exc:
            print(f"  WARNING: could not read label from {mat_path}: {exc}")
            continue

        records.append({
            'path':       str(mat_path),
            'label':      label,
            'label_name': LABEL_NAMES.get(label, 'unknown'),
        })

    print(f"Found {len(records)} samples in '{dataset_root}'")
    for lbl, name in LABEL_NAMES.items():
        count = sum(1 for r in records if r['label'] == lbl)
        print(f"  {name:12s} ({lbl}): {count} slices")

    return records


# ─────────────────────────────────────────────
# 3. Load the provided cross-validation splits
# ─────────────────────────────────────────────

def load_cv_splits(dataset_root, fold=1):
    """
    The dataset ships with 'cvind.mat' containing 5-fold CV indices.
    Returns train/test file lists for a given fold (1–5).

    cvind.mat is also MATLAB v7.3 (HDF5); we read it with h5py.
    The array is 1-D with 3,064 integer entries (one per .mat file),
    each in the range 1–5 indicating which fold the sample belongs to.

    Parameters
    ----------
    dataset_root : str   path to dataset root (where cvind.mat lives)
    fold         : int   which fold to use as test (1–5)

    Returns
    -------
    train_records, test_records : lists of record dicts (same format as collect_files)
    """
    cv_path = Path(dataset_root) / 'cvind.mat'
    if not cv_path.exists():
        raise FileNotFoundError(
            f"cvind.mat not found at {cv_path}. "
            "Download it from the Figshare dataset page."
        )

    # cvind.mat is also v7.3 HDF5 — use h5py, not scipy
    with h5py.File(str(cv_path), 'r') as f:
        cv_indices = np.array(f['cvind']).flatten().astype(int)

    all_records = collect_files(dataset_root)

    assert len(cv_indices) == len(all_records), (
        f"CV index count ({len(cv_indices)}) doesn't match "
        f"file count ({len(all_records)})"
    )

    train_records = [r for r, idx in zip(all_records, cv_indices) if idx != fold]
    test_records  = [r for r, idx in zip(all_records, cv_indices) if idx == fold]

    print(f"\nFold {fold}: {len(train_records)} train / {len(test_records)} test")
    return train_records, test_records


# ─────────────────────────────────────────────
# 4. PyTorch Dataset class
# ─────────────────────────────────────────────

class BrainTumorDataset(Dataset):
    """
    PyTorch Dataset for the Figshare brain tumor dataset.

    Parameters
    ----------
    records    : list of dicts from collect_files() or load_cv_splits()
    image_size : (H, W) to resize to, or None to keep original 512×512
    transform  : optional callable applied to (image, mask) as numpy arrays
                 before conversion to tensors

    Returns (per __getitem__)
    -------
    image : FloatTensor  shape (1, H, W)   — single-channel MRI
    mask  : LongTensor   shape (H, W)      — 0/1 segmentation mask
    label : int          tumor type (1/2/3)
    """

    def __init__(self, records, image_size=(256, 256), transform=None):
        self.records    = records
        self.image_size = image_size
        self.transform  = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        image, mask, label, _ = load_mat_file(rec['path'])

        # Optional resize
        if self.image_size is not None:
            import cv2
            h, w = self.image_size
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
            mask  = cv2.resize(mask,  (w, h), interpolation=cv2.INTER_NEAREST)

        # Optional augmentation / preprocessing transforms
        if self.transform is not None:
            image, mask = self.transform(image, mask)

        # Convert to tensors
        image_tensor = torch.from_numpy(image).unsqueeze(0)  # (1, H, W)
        mask_tensor  = torch.from_numpy(mask.astype(np.int64))  # (H, W)

        return image_tensor, mask_tensor, label


# ─────────────────────────────────────────────
# 5. Quick usage example
# ─────────────────────────────────────────────

if __name__ == '__main__':
    import matplotlib.pyplot as plt

    # ── Set this to your local dataset path ──
    DATASET_ROOT = './brain_tumor_dataset'

    # --- 5a. Load using 5-fold CV splits (recommended) ---
    train_records, test_records = load_cv_splits(DATASET_ROOT, fold=1)

    train_dataset = BrainTumorDataset(train_records, image_size=(256, 256))
    test_dataset  = BrainTumorDataset(test_records,  image_size=(256, 256))

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True,  num_workers=2)
    test_loader  = DataLoader(test_dataset,  batch_size=16, shuffle=False, num_workers=2)

    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Test  batches: {len(test_loader)}")

    # --- 5b. Inspect one sample ---
    image, mask, label = train_dataset[0]
    print(f"\nSample — image: {image.shape}, mask: {mask.shape}, "
          f"label: {LABEL_NAMES[label]}")
    print(f"  Image range : [{image.min():.3f}, {image.max():.3f}]")
    print(f"  Tumor pixels: {mask.sum().item()} / {mask.numel()}")

    # --- 5c. Quick visualisation ---
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image[0], cmap='gray');        axes[0].set_title('MRI slice')
    axes[1].imshow(mask,     cmap='gray');        axes[1].set_title('Tumor mask')
    axes[2].imshow(image[0], cmap='gray')
    axes[2].imshow(mask,     cmap='Reds', alpha=0.4)
    axes[2].set_title(f'Overlay ({LABEL_NAMES[label]})')
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.savefig('sample_visualization.png', dpi=120)
    plt.show()
    print("Saved sample_visualization.png")