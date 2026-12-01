
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(".")
CNN_DIR = ROOT / "cnn_baseline"
DATA_DIR = ROOT / "UCI HAR Dataset"

model = tf.keras.models.load_model(
    CNN_DIR / "har_cnn_full.keras",
    compile=False
)

mean = np.load(CNN_DIR / "norm_mean.npy")
std = np.load(CNN_DIR / "norm_std.npy")

signal_names = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z"
]

channels = []

for name in signal_names:
    path = DATA_DIR / "test" / "Inertial Signals" / f"{name}_test.txt"
    channels.append(
        pd.read_csv(path, sep=r"\s+", header=None).to_numpy()
    )

X_test = np.stack(channels, axis=-1).astype(np.float32)

y_test = pd.read_csv(
    DATA_DIR / "test" / "y_test.txt",
    sep=r"\s+", header=None
)[0].to_numpy() - 1

X_test_norm = (X_test - mean) / std

predictions = model.predict(
    X_test_norm,
    batch_size=64,
    verbose=1
)

y_pred = predictions.argmax(axis=1)

print("\n========== FP32 REFERENCE ==========")
print("TensorFlow:", tf.__version__)
print("Test samples:", len(X_test))
print("Input shape:", X_test.shape)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Output shape:", predictions.shape)

print("\nClassification report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=[
        "WALKING",
        "WALKING_UPSTAIRS",
        "WALKING_DOWNSTAIRS",
        "SITTING",
        "STANDING",
        "LAYING"
    ],
    digits=4
))

print("\nPrediction probability range:",
      predictions.min(), predictions.max())
