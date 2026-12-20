# WasteWise-YOLO

WasteWise-YOLO trains and evaluates Ultralytics YOLO segmentation models for
29 waste classes. The recommended dataset is the cleaned, reproducible dataset
at `datasets/multitrash_clean/`; it contains only original images with existing,
non-empty segmentation labels. No AI-generated candidate labels are included.

## Project layout

```text
datasets/
  multitrash/                 Original source dataset (local; excluded from Git)
  multitrash_clean/
    train/{images,labels}/
    valid/{images,labels}/
    test/{images,labels}/
    data.yaml                 Training configuration (29 unchanged classes)
reports/
  clean_dataset_report.md
  clean_dataset_report.json
tests/                        Unit tests
prepare_clean_dataset.py      Rebuilds the clean copy from the original dataset
requirements.txt              Training, validation, and test dependencies
requirements-auto-annotation.txt
                              Optional dependencies for legacy annotation tools
```

The root Python utilities also include dataset checks, previews, review
applications, and experimental annotation tooling. Those tools are not used to
build or train on the clean dataset. Generated candidate annotations, downloaded
model caches, and review previews are not part of the clean dataset.

## Windows installation

Python 3.13 is the currently tested version. From PowerShell, run these commands
from the project root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r .\requirements.txt
```

To run the unit tests:

```powershell
python -m unittest discover -s tests -v
```

The pinned dependencies reflect the versions used for project validation.
For CUDA training, install the PyTorch build appropriate for the installed CUDA
version using the official PyTorch installation selector, then install the
remaining requirements.

## Dataset setup

The clean dataset and its configuration are included in this project. The config
uses the preserved `train`, `valid`, and `test` splits and the original class
names/IDs (0–28). Run training commands from the project root so the relative
dataset path in `datasets/multitrash_clean/data.yaml` resolves correctly.

The original dataset is retained locally at `datasets/multitrash/` but excluded
from Git because it contains empty-label images and duplicates much of the clean
dataset. It is not required for training or evaluation. To reproduce the clean
copy with `prepare_clean_dataset.py`, obtain the original MultiTrash v1 dataset
from [Roboflow](https://app.roboflow.com/shubham-gotad/multitrash-oreqi/1) and
place its `train`, `valid`, `test`, and `data.yaml` files under
`datasets/multitrash/`. The builder refuses to overwrite an existing
`datasets/multitrash_clean/`.

The clean dataset contains 3,232 images and 3,232 matching non-empty label files
(18,994 polygon annotations). Its full per-split and class distribution is in
`reports/clean_dataset_report.md`. No additional dataset download is needed when
using the included clean dataset. The Roboflow source dataset is needed only to
rebuild that copy.

## Training

Ultralytics downloads the pretrained `yolo11n-seg.pt` model weights on first use
if they are not already cached. Weights and training outputs are ignored by Git.

```powershell
yolo segment train model=yolo11n-seg.pt data=.\datasets\multitrash_clean\data.yaml imgsz=640 epochs=100 project=.\runs name=wastewise
```

## Evaluation

Evaluate the best checkpoint from the training run on the held-out test split:

```powershell
yolo segment val model=.\runs\wastewise\weights\best.pt data=.\datasets\multitrash_clean\data.yaml split=test
```

## Dataset verification

The builder validates source labels before copying and validates the copied
dataset afterward. To check the included dataset manually, inspect the YAML and
the clean-dataset report. Do not copy candidate labels from annotation/review
outputs into the clean dataset; those files are not verified training labels.
