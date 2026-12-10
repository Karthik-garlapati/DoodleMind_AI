
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import json

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

ROOT = Path(__file__).resolve().parents[1]

tf.keras.utils.set_random_seed(42)

print("Loading preprocessed dataset...")

with np.load(ROOT / "dataset" / "processed_dataset.npz") as data:
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]

# Build CNN model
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

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Save the best-performing model
checkpoint = ModelCheckpoint(
    str(ROOT / "models" / "doodlemind.keras"),
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

print("\nStarting CNN training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=64,
    callbacks=[checkpoint, early_stopping]
)

# Save training history
with open(ROOT / "results" / "history.json", "w") as file:
    json.dump(
        {
            key: [float(v) for v in values]
            for key, values in history.history.items()
        },
        file,
        indent=4
    )

# Accuracy graph
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("DoodleMind AI - Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig(ROOT / "results" / "accuracy.png")
plt.close()

# Loss graph
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("DoodleMind AI - Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig(ROOT / "results" / "loss.png")
plt.close()

print("\nTraining completed!")
print("Best model saved in models/doodlemind.keras")
print("Training graphs saved in results folder")
