
from pathlib import Path
import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
import json
import string

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Project directories
ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results" / "letters"
RESULTS.mkdir(parents=True, exist_ok=True)

MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)

# Reproducibility
tf.keras.utils.set_random_seed(42)
rng = np.random.default_rng(42)

categories = list(string.ascii_uppercase)

# ==========================================
# 1. DATASET LOADING
# ==========================================

print("Loading EMNIST Letters dataset...")

train_ds = tfds.load(
    "emnist/letters",
    split="train",
    as_supervised=True,
    batch_size=-1,
    data_dir=str(ROOT / "dataset" / "tfds")
)

X, y = tfds.as_numpy(train_ds)

# Correct EMNIST image orientation
X = np.transpose(X, (0, 2, 1, 3))

# Convert labels to zero-based indices
y = y.astype(np.int32)

print("Original labels:", np.unique(y))

if set(np.unique(y)) == set(range(1, 27)):
    y = y - 1

assert set(np.unique(y)) == set(range(26)), \
    "Unexpected alphabet labels"

print("Corrected labels:", np.unique(y))

# ==========================================
# 2. BALANCED DATASET SELECTION
# ==========================================

indices = []

for label in range(26):

    available = np.where(y == label)[0]

    print(
        categories[label],
        "- Available images:",
        len(available)
    )

    if len(available) < 2000:
        raise ValueError(
            f"Not enough images for {categories[label]}"
        )

    selected = rng.choice(
        available,
        2000,
        replace=False
    )

    indices.extend(selected)

indices = np.array(indices)

rng.shuffle(indices)

X = X[indices]
y = y[indices]

# Normalize pixel values
X = X.astype("float32") / 255.0

# ==========================================
# 3. TRAINING, VALIDATION AND TESTING SPLIT
# ==========================================

# 70% training and 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# 15% validation and 15% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Verify all alphabet classes
assert len(np.unique(y_train)) == 26
assert len(np.unique(y_val)) == 26
assert len(np.unique(y_test)) == 26

print("\nDataset preparation completed!")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("Training classes:", len(np.unique(y_train)))
print("Validation classes:", len(np.unique(y_val)))
print("Testing classes:", len(np.unique(y_test)))

# Release unnecessary arrays
del X, y, X_temp, y_temp, train_ds

# ==========================================
# 4. DATASET VISUALIZATION
# ==========================================

fig, axes = plt.subplots(
    4, 7, figsize=(12, 8)
)

for i, ax in enumerate(axes.flat):

    ax.axis("off")

    if i < 26:

        index = np.where(y_train == i)[0][0]

        ax.imshow(
            X_train[index, :, :, 0],
            cmap="gray"
        )

        ax.set_title(categories[i])

plt.suptitle("EMNIST - Handwritten Alphabet Samples")
plt.tight_layout()
plt.savefig(RESULTS / "dataset_samples.png")
plt.close()

# ==========================================
# 5. CNN MODEL ARCHITECTURE
# ==========================================

model = models.Sequential([

    layers.Input(shape=(28, 28, 1)),

    layers.Conv2D(
        32, (3, 3), activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(
        64, (3, 3), activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(
        128, activation="relu"
    ),

    layers.Dropout(0.3),

    layers.Dense(
        26, activation="softmax"
    )
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# 6. TRAINING CALLBACKS
# ==========================================

checkpoint = ModelCheckpoint(
    str(MODELS / "letters.keras"),
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# ==========================================
# 7. MODEL TRAINING
# ==========================================

print("\nStarting alphabet recognition training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=128,
    callbacks=[
        checkpoint,
        early_stopping
    ]
)

# Load best-performing model
model = tf.keras.models.load_model(
    MODELS / "letters.keras"
)

# ==========================================
# 8. MODEL EVALUATION
# ==========================================

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

predictions = model.predict(
    X_test,
    verbose=0
)

y_pred = np.argmax(
    predictions,
    axis=1
)

report = classification_report(
    y_test,
    y_pred,
    labels=list(range(26)),
    target_names=categories,
    zero_division=0
)

print("\nClassification Report:")
print(report)

# ==========================================
# 9. SAVE ALPHABET LABELS
# ==========================================

with open(
    MODELS / "letter_labels.json",
    "w"
) as f:

    json.dump(
        categories,
        f,
        indent=4
    )

# ==========================================
# 10. SAVE TRAINING HISTORY
# ==========================================

with open(
    RESULTS / "history.json",
    "w"
) as f:

    json.dump(
        {
            key: [
                float(v) for v in values
            ]
            for key, values in history.history.items()
        },
        f,
        indent=4
    )

# ==========================================
# 11. SAVE EVALUATION METRICS
# ==========================================

metrics = {

    "test_accuracy": float(test_accuracy),

    "test_loss": float(test_loss),

    "test_images": int(len(X_test)),

    "correct_predictions": int(
        np.sum(y_pred == y_test)
    ),

    "incorrect_predictions": int(
        np.sum(y_pred != y_test)
    ),

    "classification_report": classification_report(
        y_test,
        y_pred,
        labels=list(range(26)),
        target_names=categories,
        output_dict=True,
        zero_division=0
    ),

    "dataset_source": "EMNIST Letters training split",

    "split_method": "Custom stratified 70/15/15",

    "training_images": int(len(X_train)),

    "validation_images": int(len(X_val))
}

with open(
    RESULTS / "metrics.json",
    "w"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )

with open(
    RESULTS / "classification_report.txt",
    "w"
) as f:

    f.write(report)

# ==========================================
# 12. ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation"
)

plt.title("EMNIST - CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    RESULTS / "accuracy.png"
)

plt.close()

# ==========================================
# 13. LOSS GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training"
)

plt.plot(
    history.history["val_loss"],
    label="Validation"
)

plt.title("EMNIST - CNN Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    RESULTS / "loss.png"
)

plt.close()

# ==========================================
# 14. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(26))
)

fig, ax = plt.subplots(
    figsize=(14, 12)
)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=categories
).plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("EMNIST - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULTS / "confusion_matrix.png",
    dpi=150
)

plt.close()

# ==========================================
# 15. INDIVIDUAL LETTER ACCURACY
# ==========================================

category_accuracy = (
    cm.diagonal() / cm.sum(axis=1)
) * 100

plt.figure(figsize=(12, 5))

plt.bar(
    categories,
    category_accuracy
)

plt.ylim(0, 100)
plt.xlabel("Letter")
plt.ylabel("Accuracy (%)")
plt.title("Individual Letter Accuracy")
plt.tight_layout()

plt.savefig(
    RESULTS / "category_accuracy.png"
)

plt.close()

# ==========================================
# 16. FINAL TRAINING SUMMARY
# ==========================================

print("\n" + "=" * 45)

print("ALPHABET MODEL TRAINING COMPLETED")

print("=" * 45)

print(
    f"Test Accuracy: {test_accuracy * 100:.2f}%"
)

print(
    f"Test Loss: {test_loss:.4f}"
)

print(
    f"Correct Predictions: {metrics['correct_predictions']}"
)

print(
    f"Incorrect Predictions: {metrics['incorrect_predictions']}"
)

print("Model saved: models/letters.keras")

print("Results saved: results/letters/")
