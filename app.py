
from flask import Flask, render_template, request, jsonify, send_from_directory
from pathlib import Path
from PIL import Image
import os
import tensorflow as tf
import numpy as np
import base64
import io
import json
import sqlite3

ROOT = Path(__file__).resolve().parent

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = (
    4 * 1024 * 1024 if os.environ.get("VERCEL") else 5 * 1024 * 1024
)

# ==========================================
# 1. MULTI-DOMAIN MODEL CONFIGURATION
# ==========================================

DOMAIN_CONFIG = {
    "objects": {
        "name": "Objects",
        "model": "doodlemind.keras",
        "labels": "labels.json",
        "dataset": "Google Quick Draw",
        "results": ROOT / "results",
        "image_size": 24
    },
    "digits": {
        "name": "Numbers",
        "model": "digits.keras",
        "labels": "digit_labels.json",
        "dataset": "MNIST",
        "results": ROOT / "results" / "digits",
        "image_size": 20
    },
    "letters": {
        "name": "Alphabets",
        "model": "letters.keras",
        "labels": "letter_labels.json",
        "dataset": "EMNIST",
        "results": ROOT / "results" / "letters",
        "image_size": 20
    }
}

MODELS = {}

print("=" * 50)
print("INITIALIZING DOODLEMIND AI 2.0")
print("=" * 50)

# ==========================================
# 2. LOAD ALL THREE CNN MODELS
# ==========================================

for domain, config in DOMAIN_CONFIG.items():

    print(f"Loading {config['name']} model...")

    model = tf.keras.models.load_model(
        ROOT / "models" / config["model"],
        compile=False
    )

    with open(
        ROOT / "models" / config["labels"],
        encoding="utf-8"
    ) as f:
        categories = json.load(f)

    categories = [str(label) for label in categories]

    if model.output_shape[-1] != len(categories):
        raise ValueError(
            f"Model and label mismatch: {domain}"
        )

    conv_layers = [
        layer.output
        for layer in model.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]

    feature_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=conv_layers
    )

    MODELS[domain] = {
        "model": model,
        "categories": categories,
        "feature_model": feature_model
    }

    print(
        f"{config['name']} model loaded "
        f"successfully ({len(categories)} classes)"
    )

print("All three CNN models loaded successfully!")

# ==========================================
# 3. LEADERBOARD DATABASE
# ==========================================

DB = (
    Path("/tmp/doodlemind-scores.db")
    if os.environ.get("VERCEL")
    else ROOT / "database" / "scores.db"
)
DB.parent.mkdir(parents=True, exist_ok=True)

with sqlite3.connect(DB) as conn:

    conn.execute("""
        CREATE TABLE IF NOT EXISTS scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            mode TEXT,
            score INTEGER,
            domain TEXT DEFAULT 'objects',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Upgrade existing database without deleting scores
    columns = [
        row[1]
        for row in conn.execute(
            "PRAGMA table_info(scores)"
        ).fetchall()
    ]

    if "domain" not in columns:

        conn.execute("""
            ALTER TABLE scores
            ADD COLUMN domain TEXT DEFAULT 'objects'
        """)

    conn.commit()

print("Leaderboard database ready!")

# ==========================================
# 4. DOMAIN VALIDATION
# ==========================================

def validate_domain(domain):

    if domain not in MODELS:
        raise ValueError("Invalid recognition domain.")

    return domain

# ==========================================
# 5. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image_data, domain="objects"):

    validate_domain(domain)

    raw = base64.b64decode(
        image_data.split(",", 1)[1]
    )

    image = Image.open(
        io.BytesIO(raw)
    ).convert("RGBA")

    # Convert transparent background to white
    background = Image.new(
        "RGBA",
        image.size,
        "white"
    )

    background.alpha_composite(image)

    # Convert to grayscale
    gray = np.array(
        background.convert("L")
    )

    # White strokes on black background
    inverted = 255 - gray

    rows, cols = np.where(inverted > 30)

    if len(rows) == 0:
        raise ValueError(
            "Please draw something first."
        )

    # Crop unnecessary blank space
    cropped = inverted[
        rows.min():rows.max() + 1,
        cols.min():cols.max() + 1
    ]

    sketch = Image.fromarray(cropped)

    target_size = DOMAIN_CONFIG[domain]["image_size"]

    # Resize while maintaining aspect ratio
    scale = target_size / max(
        sketch.width,
        sketch.height
    )

    new_width = max(
        1,
        round(sketch.width * scale)
    )

    new_height = max(
        1,
        round(sketch.height * scale)
    )

    sketch = sketch.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Create 28x28 model input
    canvas = Image.new(
        "L",
        (28, 28),
        0
    )

    canvas.paste(
        sketch,
        (
            (28 - sketch.width) // 2,
            (28 - sketch.height) // 2
        )
    )

    # Normalize pixels between 0 and 1
    array = np.array(
        canvas
    ).astype("float32") / 255.0

    return array.reshape(
        1, 28, 28, 1
    )

# ==========================================
# 6. FEATURE MAP ENCODING
# ==========================================

def encode_feature(feature):

    feature = feature - feature.min()

    if feature.max() > 0:
        feature = feature / feature.max()

    image = Image.fromarray(
        (feature * 255).astype(np.uint8)
    )

    image = image.resize(
        (100, 100),
        Image.Resampling.NEAREST
    )

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="PNG"
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

# ==========================================
# 7. HOME PAGE
# ==========================================

@app.route("/health")
def health():

    return jsonify({
        "status": "ok"
    })


@app.route("/")
def home():

    domains = {
        domain: {
            "name": config["name"],
            "categories": MODELS[domain]["categories"],
            "dataset": config["dataset"]
        }
        for domain, config in DOMAIN_CONFIG.items()
    }

    return render_template(
        "index.html",
        categories=MODELS["objects"]["categories"],
        domains=domains
    )

# ==========================================
# 8. AVAILABLE MODELS API
# ==========================================

@app.route("/models")
def available_models():

    return jsonify({
        domain: {
            "name": config["name"],
            "dataset": config["dataset"],
            "categories": MODELS[domain]["categories"],
            "class_count": len(
                MODELS[domain]["categories"]
            ),
            "parameters": int(
                MODELS[domain]["model"].count_params()
            ),
            "input_shape": [28, 28, 1]
        }
        for domain, config in DOMAIN_CONFIG.items()
    })

# ==========================================
# 9. MULTI-DOMAIN PREDICTION
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        domain = validate_domain(
            data.get("domain", "objects")
        )

        selected = MODELS[domain]

        model = selected["model"]
        categories = selected["categories"]
        feature_model = selected["feature_model"]

        image = preprocess_image(
            data["image"],
            domain
        )

        # Perform CNN inference
        prediction = model(
            image,
            training=False
        ).numpy()[0]

        ranked = np.argsort(
            prediction
        )[::-1]

        probabilities = [
            {
                "label": categories[int(i)],
                "confidence": round(
                    float(prediction[i]) * 100,
                    2
                )
            }
            for i in ranked
        ]

        # Extract convolutional feature maps
        activations = feature_model(
            image,
            training=False
        )

        if not isinstance(activations, (list, tuple)):
            activations = [activations]

        feature_maps = []

        for index, activation in enumerate(activations):

            activation = activation.numpy()[0]

            maps = [
                encode_feature(
                    activation[:, :, i]
                )
                for i in range(
                    min(8, activation.shape[-1])
                )
            ]

            feature_maps.append({
                "layer": f"Convolution Layer {index + 1}",
                "shape": list(activation.shape),
                "total_filters": int(
                    activation.shape[-1]
                ),
                "maps": maps
            })

        return jsonify({

            "domain": domain,

            "model_name": DOMAIN_CONFIG[domain]["name"],

            "dataset": DOMAIN_CONFIG[domain]["dataset"],

            "prediction": probabilities[0]["label"],

            "confidence": probabilities[0]["confidence"],

            "probabilities": probabilities,

            "feature_maps": feature_maps,

            "processed_image": encode_feature(
                image[0, :, :, 0]
            )
        })

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 400

# ==========================================
# 10. MODEL-SPECIFIC ANALYTICS
# ==========================================

@app.route("/analytics")
def analytics():

    try:

        domain = validate_domain(
            request.args.get(
                "domain",
                "objects"
            )
        )

        results = DOMAIN_CONFIG[domain]["results"]

        with open(
            results / "metrics.json",
            encoding="utf-8"
        ) as f:
            metrics = json.load(f)

        with open(
            results / "history.json",
            encoding="utf-8"
        ) as f:
            history = json.load(f)

        prefix = (
            "/results/"
            if domain == "objects"
            else f"/results/{domain}/"
        )

        return jsonify({

            "domain": domain,

            "name": DOMAIN_CONFIG[domain]["name"],

            "dataset": DOMAIN_CONFIG[domain]["dataset"],

            "metrics": metrics,

            "history": history,

            "images": {
                "accuracy": prefix + "accuracy.png",
                "loss": prefix + "loss.png",
                "confusion_matrix": prefix + "confusion_matrix.png",
                "category_accuracy": prefix + "category_accuracy.png",
                "dataset_samples": prefix + "dataset_samples.png"
            }
        })

    except FileNotFoundError:

        return jsonify({
            "error": "Analytics files are unavailable for this model."
        }), 404

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 400

# ==========================================
# 11. THREE-MODEL PERFORMANCE COMPARISON
# ==========================================

@app.route("/comparison")
def comparison():

    results = []

    for domain, config in DOMAIN_CONFIG.items():

        metrics_file = (
            config["results"] / "metrics.json"
        )

        item = {
            "domain": domain,
            "name": config["name"],
            "dataset": config["dataset"],
            "classes": len(
                MODELS[domain]["categories"]
            ),
            "parameters": int(
                MODELS[domain]["model"].count_params()
            ),
            "model_size_mb": round(
                (
                    ROOT / "models" / config["model"]
                ).stat().st_size / 1_000_000,
                2
            ),
            "accuracy": None,
            "loss": None,
            "test_images": None
        }

        if metrics_file.exists():

            with open(
                metrics_file,
                encoding="utf-8"
            ) as f:
                metrics = json.load(f)

            accuracy = metrics.get("test_accuracy")

            item.update({
                "accuracy": (
                    round(float(accuracy) * 100, 2)
                    if accuracy is not None
                    else None
                ),
                "loss": metrics.get("test_loss"),
                "test_images": metrics.get("test_images"),
                "correct_predictions": metrics.get(
                    "correct_predictions"
                ),
                "incorrect_predictions": metrics.get(
                    "incorrect_predictions"
                )
            })

        results.append(item)

    return jsonify(results)

# ==========================================
# 12. RESULT IMAGES
# ==========================================

@app.route("/results/<path:filename>")
def result_files(filename):

    return send_from_directory(
        ROOT / "results",
        filename
    )

# ==========================================
# 13. DOMAIN-SPECIFIC LEADERBOARD
# ==========================================

@app.route("/scores", methods=["GET", "POST"])
def scores():

    try:

        with sqlite3.connect(DB) as conn:

            if request.method == "POST":

                data = request.get_json()

                domain = validate_domain(
                    data.get(
                        "domain",
                        "objects"
                    )
                )

                score = int(
                    data.get("score", 0)
                )

                if score < 0:
                    raise ValueError(
                        "Score cannot be negative."
                    )

                conn.execute("""
                    INSERT INTO scores
                    (name, mode, score, domain)
                    VALUES (?, ?, ?, ?)
                """, (
                    str(
                        data.get("name", "Player")
                    )[:40],
                    str(
                        data.get("mode", "Quick Draw")
                    )[:40],
                    score,
                    domain
                ))

                conn.commit()

                return jsonify({
                    "success": True
                })

            domain = request.args.get(
                "domain",
                "objects"
            )

            if domain == "all":

                rows = conn.execute("""
                    SELECT name, mode, score, domain
                    FROM scores
                    ORDER BY score DESC, id ASC
                    LIMIT 10
                """).fetchall()

            else:

                validate_domain(domain)

                rows = conn.execute("""
                    SELECT name, mode, score, domain
                    FROM scores
                    WHERE domain = ?
                    ORDER BY score DESC, id ASC
                    LIMIT 10
                """, (domain,)).fetchall()

        return jsonify([
            {
                "name": row[0],
                "mode": row[1],
                "score": row[2],
                "domain": row[3]
            }
            for row in rows
        ])

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 400

# ==========================================
# 14. APPLICATION STARTUP
# ==========================================

if __name__ == "__main__":

    print("\n" + "=" * 50)

    print("DOODLEMIND AI 2.0 IS READY!")

    print("=" * 50)

    print("Objects: 10 classes")
    print("Numbers: 10 classes")
    print("Alphabets: 26 classes")
    print("Total: 46 recognition classes")

    print("\nWebsite: http://127.0.0.1:5000")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
