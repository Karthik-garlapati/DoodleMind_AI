
from pathlib import Path
import numpy as np
import json
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"

MODELS_DIR.mkdir(exist_ok=True)

CATEGORIES = [
    "cat",
    "car",
    "house",
    "tree",
    "airplane",
    "fish",
    "umbrella",
    "clock",
    "bicycle",
    "apple"
]

images = []
labels = []

print("Loading dataset...")

for label, category in enumerate(CATEGORIES):
    data = np.load(DATASET_DIR / f"{category}.npy")

    images.append(data)
    labels.extend([label] * len(data))

    print(f"Loaded {category}: {len(data)} images")

X = np.concatenate(images, axis=0)
y = np.array(labels, dtype=np.int32)

# Reshape into CNN-compatible format
X = X.reshape(-1, 28, 28, 1)

# Normalize pixel values
X = X.astype("float32") / 255.0

# 70% training and 30% temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Split remaining data into validation and testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Save processed dataset
np.savez_compressed(
    DATASET_DIR / "processed_dataset.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test
)

# Save class labels
with open(MODELS_DIR / "labels.json", "w") as file:
    json.dump(CATEGORIES, file, indent=4)

print("\nPreprocessing completed!")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)
print("Processed dataset saved successfully!")
