
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import json

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Load trained model
print("Loading trained CNN model...")

model = tf.keras.models.load_model(
    ROOT / "models" / "doodlemind.keras"
)

# Load unseen test dataset
with np.load(
    ROOT / "dataset" / "processed_dataset.npz"
) as data:
    X_test = data["X_test"]
    y_test = data["y_test"]

# Load category names
with open(ROOT / "models" / "labels.json") as file:
    categories = json.load(file)

# Evaluate model
print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(
    X_test, y_test, verbose=1
)

# Generate predictions
probabilities = model.predict(X_test, verbose=0)
y_pred = np.argmax(probabilities, axis=1)

print("\n" + "=" * 45)
print("DOODLEMIND AI - MODEL EVALUATION")
print("=" * 45)

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Images: {len(X_test)}")
print(f"Correct Predictions: {np.sum(y_pred == y_test)}")
print(f"Incorrect Predictions: {np.sum(y_pred != y_test)}")

# Classification report
report = classification_report(
    y_test,
    y_pred,
    labels=list(range(len(categories))),
    target_names=categories,
    zero_division=0
)

print("\nClassification Report:\n")
print(report)

with open(
    RESULTS_DIR / "classification_report.txt", "w"
) as file:
    file.write(report)

# Save evaluation metrics
metrics = {
    "test_accuracy": float(test_accuracy),
    "test_loss": float(test_loss),
    "test_images": int(len(X_test)),
    "correct_predictions": int(np.sum(y_pred == y_test)),
    "incorrect_predictions": int(np.sum(y_pred != y_test)),
    "classification_report": classification_report(
        y_test,
        y_pred,
        labels=list(range(len(categories))),
        target_names=categories,
        output_dict=True,
        zero_division=0
    )
}

with open(RESULTS_DIR / "metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

# Generate confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(len(categories)))
)

fig, ax = plt.subplots(figsize=(10, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=categories
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("DoodleMind AI - Confusion Matrix")
plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=200
)
plt.close()

# Individual category accuracy
category_accuracy = (
    cm.diagonal() / cm.sum(axis=1)
) * 100

plt.figure(figsize=(10, 5))
plt.bar(categories, category_accuracy)
plt.ylim(0, 100)
plt.ylabel("Accuracy (%)")
plt.title("Individual Category Accuracy")
plt.xticks(rotation=45)

for i, accuracy in enumerate(category_accuracy):
    plt.text(
        i,
        accuracy + 1,
        f"{accuracy:.1f}%",
        ha="center",
        fontsize=8
    )

plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "category_accuracy.png",
    dpi=200
)
plt.close()

print("\nEvaluation completed successfully!")
print("All evaluation results saved in results folder.")
