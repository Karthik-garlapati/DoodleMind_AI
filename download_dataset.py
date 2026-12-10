
from pathlib import Path
import requests
import numpy as np
import tempfile
import shutil

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
DATASET_DIR.mkdir(exist_ok=True)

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

SAMPLES_PER_CLASS = 2000

BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"

rng = np.random.default_rng(42)

for category in CATEGORIES:
    output_path = DATASET_DIR / f"{category}.npy"

    if output_path.exists():
        print(f"{category}: Already downloaded")
        continue

    print(f"Downloading {category}...")

    url = BASE_URL + category + ".npy"

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / f"{category}.npy"

        with requests.get(url, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()

            with open(temp_path, "wb") as file:
                shutil.copyfileobj(response.raw, file)

        data = np.load(temp_path)

        indices = rng.choice(
            len(data),
            SAMPLES_PER_CLASS,
            replace=False
        )

        selected_data = data[indices]
        np.save(output_path, selected_data)

        print(f"{category}: Saved {len(selected_data)} images")

print("\nDataset download completed!")
print(f"Categories: {len(CATEGORIES)}")
print(f"Total images: {len(CATEGORIES) * SAMPLES_PER_CLASS}")
