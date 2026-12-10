
from pathlib import Path
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import json

from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results" / "digits"
RESULTS.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(42)

print("Loading MNIST dataset...")

(X, y), (X_test, y_test) = mnist.load_data()

# Normalize and reshape images
X = X.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

X = X.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

# Training and validation split
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.10,
    random_state=42,
    stratify=y
)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# Build CNN
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(10, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

checkpoint = ModelCheckpoint(
    str(ROOT / "models" / "digits.keras"),
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

print("\nStarting digit recognition training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=128,
    callbacks=[checkpoint, early_stopping]
)

# Load best model
model = tf.keras.models.load_model(
    ROOT / "models" / "digits.keras"
)

# Evaluate model
test_loss, test_accuracy = model.evaluate(
    X_test, y_test, verbose=1
)

predictions = model.predict(
    X_test, verbose=0
)

y_pred = np.argmax(predictions, axis=1)

categories = [str(i) for i in range(10)]

report = classification_report(
    y_test,
    y_pred,
    labels=list(range(10)),
    target_names=categories,
    zero_division=0
)

print("\nClassification Report:")
print(report)

# Save labels
with open(ROOT / "models" / "digit_labels.json", "w") as f:
    json.dump(categories, f, indent=4)

# Save training history
with open(RESULTS / "history.json", "w") as f:
    json.dump(
        {
            key: [float(v) for v in values]
            for key, values in history.history.items()
        },
        f,
        indent=4
    )

# Save metrics
metrics = {
    "test_accuracy": float(test_accuracy),
    "test_loss": float(test_loss),
    "test_images": int(len(X_test)),
    "correct_predictions": int(np.sum(y_pred == y_test)),
    "incorrect_predictions": int(np.sum(y_pred != y_test)),
    "classification_report": classification_report(
        y_test,
        y_pred,
        labels=list(range(10)),
        target_names=categories,
        output_dict=True,
        zero_division=0
    )
}

with open(RESULTS / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

with open(RESULTS / "classification_report.txt", "w") as f:
    f.write(report)

# Accuracy graph
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("MNIST - CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig(RESULTS / "accuracy.png")
plt.close()

# Loss graph
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("MNIST - CNN Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig(RESULTS / "loss.png")
plt.close()

# Confusion matrix
cm = confusion_matrix(
    y_test, y_pred, labels=list(range(10))
)

fig, ax = plt.subplots(figsize=(10, 8))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=categories
).plot(ax=ax, cmap="Blues")

plt.title("MNIST - Confusion Matrix")
plt.tight_layout()
plt.savefig(RESULTS / "confusion_matrix.png")
plt.close()

# Individual digit accuracy
category_accuracy = cm.diagonal() / cm.sum(axis=1) * 100

plt.figure(figsize=(10, 5))
plt.bar(categories, category_accuracy)
plt.ylim(0, 100)
plt.xlabel("Digit")
plt.ylabel("Accuracy (%)")
plt.title("Individual Digit Accuracy")
plt.tight_layout()
plt.savefig(RESULTS / "category_accuracy.png")
plt.close()

# Dataset samples
fig, axes = plt.subplots(2, 5, figsize=(10, 5))

for digit, ax in enumerate(axes.flat):
    index = np.where(y_train == digit)[0][0]
    ax.imshow(X_train[index, :, :, 0], cmap="gray")
    ax.set_title(str(digit))
    ax.axis("off")

plt.tight_layout()
plt.savefig(RESULTS / "dataset_samples.png")
plt.close()

print("\n" + "=" * 45)
print("DIGIT MODEL TRAINING COMPLETED")
print("=" * 45)

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")
print(f"Correct Predictions: {metrics['correct_predictions']}")
print(f"Incorrect Predictions: {metrics['incorrect_predictions']}")

print("Model saved: models/digits.keras")
print("Results saved: results/digits/")
