from scipy.io import loadmat

file = "data/raw/brainTumorDataPublic_1-766/1.mat"

data = loadmat(file)

print(data.keys())
