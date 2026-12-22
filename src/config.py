import os
import torch

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = "/kaggle/input/tolgadincer/labeled-chest-xray-images/chest-xray"
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_SAVE_PATH = os.environ.get(
    "MODEL_SAVE_PATH", os.path.join(MODEL_DIR, "best_model.pth")
)

# Dataset & Preprocessing
CLASS_NAMES = ["Normal", "Pneumonia"]
NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SIZE = 224
COLOR_JITTER_BRIGHTNESS = 0.10
COLOR_JITTER_CONTRAST = 0.11
COLOR_JITTER_SATURATION = 0.3
COLOR_JITTER_HUE = 0.1
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# Training Hyperparameters
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.01
MOMENTUM = 0.9
STEP_SIZE = 6
GAMMA = 0.5
NUM_WORKERS = 2 if os.path.exists("/kaggle") else 0

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
