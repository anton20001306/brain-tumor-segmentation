# Brain Tumor Segmentation
**EE7204 / EC7205 Mini Project — University of Ruhuna**

Hybrid FCM + U-Net framework for brain tumor segmentation from MRI, with structured
preprocessing ablation and loss function comparison.

---

## Setup

```bash
# 1. Clone / download the project
cd brain_tumor_segmentation

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install as editable package (lets you import src.* from anywhere)
pip install -e .

# 4. Download the dataset
#    https://figshare.com/articles/dataset/brain_tumor_dataset/1512427
#    Extract so the layout is: data/raw/1/, data/raw/2/, data/raw/3/, data/raw/cvind.mat
```

---

## Usage

```bash
# Preprocess and save .npy arrays
python -m src.preprocess

# Run FCM on preprocessed images
python -m src.fcm

# Train (reads all settings from config.yaml)
python -m src.train

# Evaluate a saved run
python -m src.evaluate --run experiments/run_hybrid_full_preproc_fold1_*/
```

---

## Ablation study

Edit `config.yaml` to toggle preprocessing steps or switch loss functions, then re-run
`src/train.py`. Each run is saved to a timestamped folder under `experiments/`.

| Run | Loss | Bias | Norm | Denoise | CLAHE |
|-----|------|------|------|---------|-------|
| 1   | CE       | ✓ | ✓ | ✓ | ✓ |
| 2   | Dice     | ✓ | ✓ | ✓ | ✓ |
| 3   | Hybrid   | ✓ | ✓ | ✓ | ✓ |
| 4   | Hybrid   | ✗ | ✓ | ✓ | ✓ |
| 5   | Hybrid   | ✓ | ✓ | ✓ | ✗ |

---

## Project structure

```
brain_tumor_segmentation/
├── data/
│   ├── raw/          ← original .mat files (not committed to git)
│   └── processed/    ← preprocessed .npy arrays
├── src/
│   ├── __init__.py
│   ├── utils.py          shared helpers, config loader, seed
│   ├── dataset_loader.py load .mat files, CV splits, PyTorch Dataset
│   ├── preprocess.py     bias correction, normalisation, CLAHE
│   ├── features.py       edge, texture, entropy, FFT features
│   ├── fcm.py            Fuzzy C-Means clustering
│   ├── model.py          U-Net architecture
│   ├── losses.py         CE, Dice, Hybrid loss
│   ├── train.py          training loop + checkpointing
│   └── evaluate.py       metrics + ablation table
├── experiments/      ← one sub-folder per run (not committed)
├── config.yaml       ← all hyperparameters
├── setup.py
├── requirements.txt
└── README.md
```

---

## Team

| Index | Name |
|-------|------|
| EG/2021/4817 | Sooriyaarachchi S.A.O.N. |
| EG/2021/4849 | Warnakulasooriya A.B. |
| EG/2021/4816 | Sivanujan S. |
| EG/2021/4512 | Fernando W.A.P.N. |