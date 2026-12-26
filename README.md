# BiRel-PGNet

Reproducibility repository for the paper:

**BiRel-PGNet: A Bi-Relational Patch Graph Network for Source Camera Identification**

by Prakarsh Awasthi, Department of Computing Technologies, SRM Institute of Science and Technology, and Vishwas Rathi, Department of Computer Engineering, National Institute of Technology Kurukshetra.

## Overview

BiRel-PGNet identifies the camera that captured an image by letting the patches of that image learn from one another. A quality score selects the 100 most informative 64×64 patches, and each one becomes a node of a graph, described by ConvNeXt-Small features and its position in the image. Edges combine visual similarity and spatial proximity with learned weights. Two BiRel blocks pass information along these edges, a shared classifier predicts the camera for each patch, and a majority vote gives the camera of the image.

## What this repository contains

- `birel_pgnet_notebook.ipynb`: evaluation-only notebook for the Forchheim test images
- `custom_layers.cpython-3XX-x86_64-linux-gnu.so`: compiled model and patch selection, one file each for Python 3.10 to 3.13
- `forchheim_splits/` and `imagine_splits/`: JSON files listing the training and test images of both datasets
- `requirements.txt`: Python package dependencies

Two items are not stored in Git and must be added before running the notebook:

- `weights/birel_pgnet_forchheim.pth`: trained Forchheim checkpoint
- `data/forchheim/`: original images of the Forchheim dataset

The notebook selects the patches, runs the model, applies majority voting, and reports patch-level and image-level metrics with an image-level confusion matrix. It does not train the model, and training code is not included.

## Requirements

- Linux x86-64 (Google Colab and WSL2 also work)
- Python 3.10, 3.11, 3.12 or 3.13
- pip
- PyTorch with CUDA is recommended; the CPU also works but is slow

The compiled files do not run directly on Windows or macOS. Python loads the file that matches its version automatically.

## Setup

Clone the repository and enter its directory:

```bash
git clone https://github.com/prakarsh68/BiRel-PGNet.git
cd BiRel-PGNet
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

If your GPU needs a specific CUDA build, first install PyTorch and TorchVision with the [official PyTorch selector](https://pytorch.org/get-started/locally/).

## Dataset splits

| Dataset | Cameras | Training images | Test images | Files |
|---|---|---|---|---|
| Forchheim | 27 | 2691 | 1160 | `forchheim_splits/train_images.json`, `forchheim_splits/test_images.json` |
| Imagine | 67 | 1742 | 744 | `imagine_splits/train_images.json`, `imagine_splits/test_images.json` |

Both datasets are split about 70% for training and 30% for testing, and no image is in both sets. The images themselves are not included here.

### Public dataset links

- Forchheim dataset: [Forchheim Image Database](https://faui1-files.cs.fau.de/public/mmsec/datasets/fodb/)
- Imagine dataset: [Imagine](https://kisi.pcz.pl/imagine/)

## Download the model and Forchheim images

Download the checkpoint (597 MB) from [Google Drive](https://drive.google.com/file/d/1yraTNHvc4Pv4LPRLasjequFsxXYXMgEK/view?usp=sharing) into `weights/`, or run:

```bash
mkdir -p weights
gdown 1yraTNHvc4Pv4LPRLasjequFsxXYXMgEK -O weights/birel_pgnet_forchheim.pth
```

Put the original Forchheim images in `data/forchheim/`. Subfolders are searched automatically, and images are matched by file name. Patches do not need to be prepared, because the compiled code selects them.

## Model files

Before running the notebook, the project folder should look like this:

```
BiRel-PGNet/
├── birel_pgnet_notebook.ipynb
├── custom_layers.cpython-3XX-x86_64-linux-gnu.so
├── forchheim_splits/
│   └── test_images.json
├── weights/
│   └── birel_pgnet_forchheim.pth
└── data/
    └── forchheim/
        ├── D01_Motorola_E3_1/
        └── ...
```

## Run the evaluation

1. Open `birel_pgnet_notebook.ipynb` in Jupyter or VS Code.
2. Select the environment where the dependencies are installed.
3. Run all cells from top to bottom.

The confusion matrix is also saved in `results/forchheim/`.

## Results

| Metric | Forchheim | Imagine |
|---|---|---|
| Patch-level accuracy | 92.44% | 78.97% |
| Image-level majority-vote accuracy | 92.50% | 80.24% |
| Image-level precision (weighted) | 92.62% | 81.95% |
| Image-level recall (weighted) | 92.50% | 80.24% |
| Image-level F1-score (weighted) | 92.49% | 79.64% |
| ROC-AUC (one-vs-rest, weighted) | 0.9944 | 0.9797 |

These are the values reported in the paper. The notebook computes the **Forchheim** results only; the Imagine weights are not included.

- **ROC-AUC:** the notebook prints the macro average for Forchheim, which is 0.9945.
- **Checkpoint selection:** the released checkpoint is the training epoch with the highest patch-level accuracy on the test split. No separate validation split was used.
- **Small differences** can occur between GPUs and library versions.

## Scope

The current evaluation notebook covers only the main results on the original Forchheim images. The paper also includes the following experiments, which are not part of the notebook:

- **Imagine:** the main evaluation, whose results are listed above for reference
- **Ablation studies (Forchheim and Imagine):** visual and spatial features, and the number of BiRel blocks
- **Robustness (Forchheim only):** Gaussian noise, JPEG compression, resizing and WhatsApp processing

## License

This repository is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE) for the full license text. Third-party dependencies and datasets remain subject to their own licenses and terms.

## Authors

- Prakarsh Awasthi, SRM Institute of Science and Technology, Chennai, India (awasthiprakarsh06@gmail.com)
- Vishwas Rathi, National Institute of Technology Kurukshetra, India (vishwas@nitkkr.ac.in)
