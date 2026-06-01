from setuptools import setup, find_packages

setup(
    name="brain_tumor_segmentation",
    version="0.1.0",
    description="Hybrid FCM + U-Net brain tumor segmentation (EE7204/EC7205)",
    packages=find_packages(),          # finds src/ automatically
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "scipy>=1.10.0",
        "numpy>=1.24.0",
        "opencv-python>=4.7.0",
        "scikit-image>=0.21.0",
        "SimpleITK>=2.2.0",
        "scikit-fuzzy>=0.4.2",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "matplotlib>=3.7.0",
    ],
)