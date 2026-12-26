# BiRel-PGNet

Evaluation code and trained weights for **"BiRel-PGNet: A Bi-Relational Patch Graph Network for Source Camera Identification"** by Prakarsh Awasthi and Vishwas Rathi, submitted to *IEEE Signal Processing Letters*.

This repository reproduces the results reported for the original images of the Forchheim Image Database. The model and patch-selection code are provided in **compiled form only** (`custom_layers.*.so`); training code is not included.

## Method

1. **Patch selection:** each image is divided into non-overlapping 64×64 patches, and the 100 with the highest quality score are kept.
2. **Nodes:** a ConvNeXt-Small backbone describes how each patch looks, and a small MLP encodes where it lies in the image.
3. **Edges:** every pair of patches is connected by visual similarity and spatial proximity, with learned weights for the two relations.
4. **Reasoning:** two BiRel blocks pass information between the patches, and a shared classifier then predicts the camera for each patch.

## Contents

| Path | Purpose |
|---|---|
| `birel_pgnet_notebook.ipynb` | Runs the full evaluation and prints the metrics |
| `custom_layers.cpython-3XX-x86_64-linux-gnu.so` | Compiled model and patch selection, one file per Python version |
| `forchheim_splits/` | Train and test image lists for Forchheim |
| `imagine_splits/` | Train and test image lists for Imagine (for reference; no Imagine weights are included) |
| `data/forchheim/` | Create this folder for the original dataset images |
| `weights/` | Create this folder and put the downloaded weights here |
| `requirements.txt` | Python packages |

## Requirements

- Linux x86-64 (Google Colab and WSL2 also work)
- Python 3.10, 3.11, 3.12 or 3.13
- A CUDA GPU is recommended; the CPU also works but is slow

The compiled files do not run directly on Windows or macOS.

## Setup

```bash
git clone https://github.com/prakarsh68/BiRel-PGNet.git
cd BiRel-PGNet
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Weights:** download `birel_pgnet_forchheim.pth` (597 MB) from [Google Drive](https://drive.google.com/file/d/1yraTNHvc4Pv4LPRLasjequFsxXYXMgEK/view?usp=sharing) into `weights/`, or run:

```bash
mkdir -p weights
gdown 1yraTNHvc4Pv4LPRLasjequFsxXYXMgEK -O weights/birel_pgnet_forchheim.pth
```

**Dataset:** download the original images of the Forchheim Image Database from [Kaggle](https://www.kaggle.com/datasets/anubhavthood/forchheim-dataset) into `data/forchheim/`. The database is also available from its [authors' page](https://faui1-files.cs.fau.de/public/mmsec/datasets/fodb/). Subfolders are searched automatically, and images are matched by file name. Patches are selected automatically by the compiled code.

## Run the evaluation

```bash
jupyter notebook birel_pgnet_notebook.ipynb
```

Choose **Run All**. The notebook prints the patch-level and image-level reports, and saves the confusion matrix in `results/forchheim/`.

## Expected results (Forchheim, 27 devices)

| Metric | Value |
|---|---|
| Test images | 1160 |
| Patch-level accuracy (%) | 92.44 |
| Image-level accuracy (%) | 92.50 |
| Image-level weighted precision (%) | 92.62 |
| Image-level weighted recall (%) | 92.50 |
| Image-level weighted F1 (%) | 92.49 |
| Macro ROC-AUC (one-vs-rest) | 0.9945 |

Very small differences can occur between GPUs and library versions.

## Imagine results (67 devices, reported in the paper)

| Metric | Value |
|---|---|
| Test images | 744 |
| Patch-level accuracy (%) | 78.97 |
| Image-level accuracy (%) | 80.24 |
| Image-level weighted precision (%) | 81.95 |
| Image-level weighted recall (%) | 80.24 |
| Image-level weighted F1 (%) | 79.64 |
| Weighted ROC-AUC (one-vs-rest) | 0.9797 |

These values are copied from the paper. The notebook does not compute them, because the Imagine weights are not included; only the image lists are provided (1742 training and 744 test images). The paper's results on transformed Forchheim images (noise, JPEG, resizing, WhatsApp) are also not reproduced here.

## Evaluation protocol (Forchheim)

- **Split:** 2691 training images and 1160 test images, with no image in both. All 27 cameras appear in both sets.
- **Patches:** each image is center-cropped to a multiple of 64 pixels and divided into non-overlapping 64×64 patches. The 100 with the highest quality score are used.
- **Image-level label:** majority vote over the 100 patch predictions.
- **ROC-AUC:** one-vs-rest, calculated from the mean patch probabilities. The notebook prints the macro average (0.9945); the paper reports the support-weighted average (0.9944).
- **Checkpoint selection:** the released checkpoint is the training epoch with the highest patch-level accuracy on the test split. No separate validation split was used.

## Model size and speed

| Parameters | Model size | GFLOPs per image | Inference time per image |
|---|---|---|---|
| 52.15 M | 199.04 MB | 142.39 | 21.78 ms |

Values are from the paper, which used an NVIDIA RTX 5050 Laptop GPU.

## Citation

```bibtex
@unpublished{awasthi_birelpgnet,
  author = {Awasthi, Prakarsh and Rathi, Vishwas},
  title  = {{BiRel-PGNet}: A Bi-Relational Patch Graph Network for Source Camera Identification},
  note   = {Submitted to IEEE Signal Processing Letters}
}
```

If you use the dataset, please also cite B. Hadwiger and C. Riess, "The Forchheim Image Database for Camera Identification in the Wild", 2021, [doi:10.1007/978-3-030-68780-9_40](https://doi.org/10.1007/978-3-030-68780-9_40).

## Licence and contact

Copyright (C) 2026 Prakarsh Awasthi and Vishwas Rathi. Released under the GNU General Public License v3.0; see `LICENSE`.

For questions, contact:

- Prakarsh Awasthi, SRM Institute of Science and Technology: awasthiprakarsh06@gmail.com
- Vishwas Rathi, National Institute of Technology Kurukshetra: vishwas@nitkkr.ac.in