import csv
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

DATA = Path("processed_data/classification")
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

classes = ["glaucoma", "normal"]

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "test",
    class_names=classes,
    image_size=(224, 224),
    batch_size=16,
    shuffle=False,
    label_mode="binary"
)

y = np.concatenate([labels.numpy().ravel() for _, labels in test_ds])
actual = (y == 0).astype(int)

results = []

for name in ["resnet50", "efficientnetb0"]:
    print("\nEvaluating:", name)

    model = tf.keras.models.load_model(
        f"models/{name}_glaucoma.keras"
    )

    if name == "resnet50":
        preprocess = tf.keras.applications.resnet50.preprocess_input
    else:
        preprocess = lambda x: x

    ds = test_ds.map(
        lambda images, labels: (preprocess(images), labels)
    ).prefetch(tf.data.AUTOTUNE)

    normal_scores = model.predict(ds, verbose=0).ravel()
    glaucoma_scores = 1.0 - normal_scores
    predicted = (glaucoma_scores >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0

    row = {
        "model": name,
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "sensitivity": recall_score(actual, predicted, zero_division=0),
        "specificity": specificity,
        "f1_score": f1_score(actual, predicted, zero_division=0),
        "roc_auc": roc_auc_score(actual, glaucoma_scores),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }

    results.append(row)

    with open(RESULTS / f"{name}_confusion_matrix.txt", "w") as f:
        f.write("Rows: actual [normal, glaucoma]\n")
        f.write("Columns: predicted [normal, glaucoma]\n")
        f.write(str([[tn, fp], [fn, tp]]))

    for key, value in row.items():
        print(f"{key}: {value:.4f}" if isinstance(value, (float, np.floating)) else f"{key}: {value}")

with open(RESULTS / "corrected_classification_comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nCorrected evaluation completed.")
print("Saved: results/corrected_classification_comparison.csv")
