import h5py

with h5py.File(
    "data/raw/brainTumorDataPublic_1-766/1.mat",
    "r"
) as f:
    print(f["cjdata"]["label"][()])