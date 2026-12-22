# Lung Disease Classification

A lightweight PyTorch image classification pipeline for detecting **Pneumonia** from chest X-ray images (binary classification: `Normal` vs. `Pneumonia`).

## Overview

- **Model**: Custom compact CNN (`Net`) with `8,396` trainable parameters (11 bias-free convolutional blocks, max pooling, average pooling, and a 4×4 classification conv layer).
- **Augmentation**: `ColorJitter` applied to the training split alongside resizing, center cropping, and ImageNet normalization.
- **Training**: SGD with momentum, `StepLR` learning rate decay, and `CrossEntropyLoss`. Automatically checkpoints the `state_dict` with the best test accuracy.
- **Environment**: Configured to work out of the box on Kaggle as well as local machines via CLI flags and environment variables.

## Project Structure

```text
lung-disease-classification/
├── models/              # Saved model checkpoints (.pth, git-ignored)
├── src/
│   ├── config.py        # Paths, preprocessing settings, hyperparameters, and device
│   ├── dataset.py       # Transforms, ImageFolder loaders, and sample visualization
│   ├── model.py         # Custom CNN architecture (Net)
│   ├── train.py         # Single-epoch training loop (train_fn)
│   ├── evaluate.py      # Evaluation loop (eval_fn)
│   └── main.py          # CLI entry point for training, evaluation, and checkpointing
├── .gitignore
└── README.md
```

## Dataset

The default configuration targets the Kaggle dataset `tolgadincer/labeled-chest-xray-images` at:

```text
/kaggle/input/tolgadincer/labeled-chest-xray-images/chest-xray
```

Datasets are loaded with `torchvision.datasets.ImageFolder`, so any custom directory passed via `--data-path` (or configured via `DATA_PATH` in `src/config.py`) should follow this layout:

```text
<data-path>/
├── train/
│   ├── Normal/
│   └── Pneumonia/
└── test/
    ├── Normal/
    └── Pneumonia/
```

## Installation

```bash
pip install torch torchvision tqdm opencv-python matplotlib numpy
```

To print the layer-by-layer summary when running `src/model.py` directly, also install `torchsummary`:

```bash
pip install torchsummary
```

## Usage

### Train the Model

Run with the default settings in `src/config.py`:

```bash
python src/main.py
```

Override defaults using CLI arguments:

```bash
python src/main.py \
  --data-path /path/to/chest-xray \
  --model-save-path models/best_model.pth \
  --batch-size 32 \
  --epochs 15 \
  --lr 0.01
```

You can also override the default checkpoint location with the `MODEL_SAVE_PATH` environment variable:

```bash
MODEL_SAVE_PATH=/kaggle/working/best_model.pth python src/main.py
```

| CLI Flag | Default | Description |
| --- | --- | --- |
| `--data-path` | `/kaggle/input/tolgadincer/labeled-chest-xray-images/chest-xray` | Root directory containing `train/` and `test/` |
| `--model-save-path` | `models/best_model.pth` (or `$MODEL_SAVE_PATH`) | Output path for the best model checkpoint |
| `--batch-size` | `32` | Batch size for train and test loaders |
| `--epochs` | `15` | Number of training epochs |
| `--lr` | `0.01` | Initial learning rate for SGD |


## Data Preprocessing & Augmentation

Defined in `src/dataset.py` using parameters from `src/config.py`:

- **Train transform**:
  1. `Resize(224)`
  2. `CenterCrop(224)`
  3. `ColorJitter(brightness=0.10, contrast=0.11, saturation=0.3, hue=0.1)`
  4. `ToTensor()`
  5. `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`
- **Test transform**:
  1. `Resize(224)`
  2. `CenterCrop(224)`
  3. `ToTensor()`
  4. `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`

## Model Architecture

`Net` (`src/model.py`) accepts RGB tensors of shape `(3, 224, 224)` and outputs `2` class logits. All convolutions use `padding=0` and `bias=False` (with `BatchNorm2d` layers currently commented out).

| Layer | Operation | Output Shape | Params |
| --- | --- | --- | ---: |
| `convblock1` | Conv2d(3 → 8, 3×3) + ReLU | `(8, 222, 222)` | 216 |
| `pool11` | MaxPool2d(2, 2) | `(8, 111, 111)` | 0 |
| `convblock2` | Conv2d(8 → 16, 3×3) + ReLU | `(16, 109, 109)` | 1,152 |
| `pool22` | MaxPool2d(2, 2) | `(16, 54, 54)` | 0 |
| `convblock3` | Conv2d(16 → 10, 1×1) + ReLU | `(10, 54, 54)` | 160 |
| `pool33` | MaxPool2d(2, 2) | `(10, 27, 27)` | 0 |
| `convblock4` | Conv2d(10 → 10, 3×3) + ReLU | `(10, 25, 25)` | 900 |
| `convblock5` | Conv2d(10 → 32, 1×1) + ReLU | `(32, 25, 25)` | 320 |
| `convblock6` | Conv2d(32 → 10, 1×1) + ReLU | `(10, 25, 25)` | 320 |
| `convblock7` | Conv2d(10 → 10, 3×3) + ReLU | `(10, 23, 23)` | 900 |
| `convblock8` | Conv2d(10 → 32, 1×1) + ReLU | `(32, 23, 23)` | 320 |
| `convblock9` | Conv2d(32 → 10, 1×1) + ReLU | `(10, 23, 23)` | 320 |
| `convblock10` | Conv2d(10 → 14, 3×3) + ReLU | `(14, 21, 21)` | 1,260 |
| `convblock11` | Conv2d(14 → 16, 3×3) + ReLU | `(16, 19, 19)` | 2,016 |
| `gap` | AvgPool2d(4) | `(16, 4, 4)` | 0 |
| `convblockout` | Conv2d(16 → 2, 4×4) | `(2, 1, 1)` | 512 |
| **Total** | | **`(2,)`** | **8,396** |

