import csv
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

BASE = Path(".")
DATA = BASE / "processed_data" / "classification"
MODEL_DIR = BASE / "models"
RESULT_DIR = BASE / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 8
CLASS_NAMES = ["glaucoma", "normal"]

print("TensorFlow:", tf.__version__)
print("Loading classification datasets...")

def load_split(split, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        DATA / split,
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=shuffle
    )

train_raw = load_split("train", True)
val_raw = load_split("val", False)
test_raw = load_split("test", False)

y_test = np.concatenate([y.numpy().ravel() for _, y in test_raw])
y_test_glaucoma = (y_test == 0).astype(int)

def prepare(ds, preprocess):
    return ds.map(
        lambda images, labels: (preprocess(images), labels),
        num_parallel_calls=tf.data.AUTOTUNE
    ).prefetch(tf.data.AUTOTUNE)

def build_model(backbone_name):
    if backbone_name == "ResNet50":
        base = tf.keras.applications.ResNet50(
            weights="imagenet",
            include_top=False,
            input_shape=(224, 224, 3)
        )
        preprocess = tf.keras.applications.resnet50.preprocess_input
    else:
        base = tf.keras.applications.EfficientNetB0(
            weights="imagenet",
            include_top=False,
            input_shape=(224, 224, 3)
        )
        # EfficientNetB0 includes its own input rescaling.
        preprocess = lambda x: x

    base.trainable = False

    inputs = layers.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc")
        ]
    )
    return model, preprocess

results = []

for name in ["ResNet50", "EfficientNetB0"]:
    print("\n" + "=" * 55)
    print("TRAINING:", name)
    print("=" * 55)

    model, preprocess = build_model(name)

    train_ds = prepare(train_raw, preprocess)
    val_ds = prepare(val_raw, preprocess)
    test_ds = prepare(test_raw, preprocess)

    callbacks = [
        EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=2,
            restore_best_weights=True
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=1,
            min_lr=0.00001
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    model_path = MODEL_DIR / f"{name.lower()}_glaucoma.keras"
    model.save(model_path)
    print("Saved model:", model_path)

    predictions = model.predict(test_ds, verbose=1).ravel()

    # The folders are ordered glaucoma=0, normal=1.
    # Sigmoid output is the probability of normal.
    glaucoma_scores = 1.0 - predictions
    predicted_glaucoma = (glaucoma_scores >= 0.5).astype(int)

    accuracy = accuracy_score(y_test_glaucoma, predicted_glaucoma)
    precision = precision_score(
        y_test_glaucoma, predicted_glaucoma, zero_division=0
    )
    recall = recall_score(
        y_test_glaucoma, predicted_glaucoma, zero_division=0
    )
    f1 = f1_score(
        y_test_glaucoma, predicted_glaucoma, zero_division=0
    )
    auc = roc_auc_score(y_test_glaucoma, glaucoma_scores)

    cm = confusion_matrix(
        y_test_glaucoma, predicted_glaucoma, labels=[1, 0]
    )
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    val_auc = max(history.history["val_auc"])

    results.append({
        "model": name,
        "best_validation_auc": float(val_auc),
        "test_accuracy": float(accuracy),
        "test_precision": float(precision),
        "test_sensitivity": float(recall),
        "test_specificity": float(specificity),
        "test_f1": float(f1),
        "test_roc_auc": float(auc)
    })

    with open(RESULT_DIR / f"{name.lower()}_confusion_matrix.txt", "w") as f:
        f.write("Rows: actual [glaucoma, normal]\n")
        f.write("Columns: predicted [glaucoma, normal]\n")
        f.write(str(cm))
        f.write(f"\n\nTP={tp}, TN={tn}, FP={fp}, FN={fn}\n")

    print("\n", name, "TEST RESULTS")
    for key, value in results[-1].items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")

with open(RESULT_DIR / "classification_model_comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

best = max(results, key=lambda x: x["best_validation_auc"])

with open(RESULT_DIR / "best_classification_model.txt", "w") as f:
    f.write("Best model selected using validation ROC-AUC: ")
    f.write(best["model"])

print("\n" + "=" * 55)
print("CLASSIFICATION TRAINING COMPLETED")
print("Comparison saved:", RESULT_DIR / "classification_model_comparison.csv")
print("Best model:", best["model"])
print("Models saved in:", MODEL_DIR)
print("Results saved in:", RESULT_DIR)
