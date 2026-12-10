
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

files = sorted(DATASET_DIR.glob("*.npy"))

fig, axes = plt.subplots(
    len(files), 5,
    figsize=(10, 15),
    squeeze=False
)

total_images = 0

for i, file in enumerate(files):
    data = np.load(file)
    total_images += len(data)

    print(f"{file.stem}: {data.shape}")

    for j in range(5):
        image = data[j].reshape(28, 28)
        axes[i, j].imshow(image, cmap="gray")
        axes[i, j].axis("off")

        if j == 0:
            axes[i, j].set_title(file.stem)

plt.suptitle("DoodleMind AI - Dataset Samples")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "dataset_samples.png",
    dpi=150
)

print(f"\nTotal images: {total_images}")
print("Dataset visualization completed!")

plt.show()
