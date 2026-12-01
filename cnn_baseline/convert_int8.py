
from pathlib import Path
import hashlib
import numpy as np
import tensorflow as tf

from sklearn.metrics import accuracy_score, classification_report


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
CNN_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "UCI HAR Dataset"

MODEL_PATH = CNN_DIR / "har_cnn_full.keras"
MEAN_PATH = CNN_DIR / "norm_mean.npy"
STD_PATH = CNN_DIR / "norm_std.npy"

OUTPUT_PATH = CNN_DIR / "har_cnn_int8.tflite"
EXPECTED_FP32_ACCURACY = 0.8920936545639634

CALIBRATION_SAMPLES_PER_CLASS = 200
RANDOM_SEED = 42

SIGNAL_NAMES = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]

CLASS_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]


# ============================================================
# SAFETY AND FILE HELPERS
# ============================================================

def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def check_files():
    required = [
        MODEL_PATH,
        MEAN_PATH,
        STD_PATH,
        DATA_DIR / "train" / "y_train.txt",
        DATA_DIR / "test" / "y_test.txt",
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required file missing: {path}")

    for split in ["train", "test"]:
        for signal in SIGNAL_NAMES:
            path = (
                DATA_DIR
                / split
                / "Inertial Signals"
                / f"{signal}_{split}.txt"
            )

            if not path.is_file():
                raise FileNotFoundError(f"Missing signal file: {path}")

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. "
            "Move or rename it before creating a new conversion."
        )


# ============================================================
# LOAD UCI HAR DATA
# ============================================================

def load_split(split: str):
    channels = []

    for signal in SIGNAL_NAMES:
        path = (
            DATA_DIR
            / split
            / "Inertial Signals"
            / f"{signal}_{split}.txt"
        )

        values = np.loadtxt(path, dtype=np.float32)
        channels.append(values)

    X = np.stack(channels, axis=-1).astype(np.float32)

    label_path = DATA_DIR / split / f"y_{split}.txt"
    y = np.loadtxt(label_path, dtype=np.int64).reshape(-1) - 1

    assert X.ndim == 3
    assert X.shape[1:] == (128, 9)
    assert len(X) == len(y)
    assert np.isfinite(X).all()

    return X, y


# ============================================================
# LOAD EXISTING NORMALIZATION
# ============================================================

def normalize_data(X, mean, std):
    assert mean.shape == (1, 1, 9)
    assert std.shape == (1, 1, 9)
    assert np.all(std > 0)

    X_norm = (X - mean) / std

    assert X_norm.shape == X.shape
    assert np.isfinite(X_norm).all()

    return X_norm.astype(np.float32)


# ============================================================
# BUILD BALANCED REPRESENTATIVE DATASET
# ============================================================

def build_representative_samples(X_train, y_train):
    rng = np.random.default_rng(RANDOM_SEED)

    selected_indices = []

    for class_id in range(6):
        class_indices = np.where(y_train == class_id)[0]

        if len(class_indices) == 0:
            raise ValueError(
                f"No training samples found for class {class_id}"
            )

        count = min(
            CALIBRATION_SAMPLES_PER_CLASS,
            len(class_indices),
        )

        selected = rng.choice(
            class_indices,
            size=count,
            replace=False,
        )

        selected_indices.extend(selected.tolist())

    selected_indices = np.array(selected_indices)
    rng.shuffle(selected_indices)

    X_calibration = X_train[selected_indices]

    print("\nCalibration dataset:")
    print("Samples:", len(X_calibration))

    for class_id, name in enumerate(CLASS_NAMES):
        count = np.sum(y_train[selected_indices] == class_id)
        print(f"{name}: {count}")

    def representative_dataset():
        for sample in X_calibration:
            yield [sample[np.newaxis, ...].astype(np.float32)]

    return representative_dataset


# ============================================================
# QUANTIZE INPUT FOR INT8 INFERENCE
# ============================================================

def quantize_input(X, input_detail):
    scale, zero_point = input_detail["quantization"]

    if scale <= 0:
        raise ValueError("Invalid input quantization scale.")

    dtype = input_detail["dtype"]

    if dtype != np.int8:
        raise TypeError(f"Expected INT8 input, got {dtype}")

    limits = np.iinfo(dtype)

    X_quantized = np.rint(X / scale + zero_point)
    X_quantized = np.clip(
        X_quantized,
        limits.min,
        limits.max,
    )

    return X_quantized.astype(dtype)


# ============================================================
# EVALUATE INT8 TFLITE MODEL
# ============================================================

def evaluate_int8(tflite_model, X_test, y_test):
    interpreter = tf.lite.Interpreter(
        model_content=tflite_model,
        num_threads=1,
    )

    interpreter.allocate_tensors()

    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    print("\nTFLite tensor information:")
    print("Input shape:", input_detail["shape"])
    print("Input dtype:", input_detail["dtype"])
    print("Input quantization:", input_detail["quantization"])
    print("Output shape:", output_detail["shape"])
    print("Output dtype:", output_detail["dtype"])
    print("Output quantization:", output_detail["quantization"])

    if input_detail["dtype"] != np.int8:
        raise TypeError("TFLite input is not INT8.")

    if output_detail["dtype"] != np.int8:
        raise TypeError("TFLite output is not INT8.")

    predictions = []

    for index in range(len(X_test)):
        sample = X_test[index:index + 1]

        quantized_sample = quantize_input(
            sample,
            input_detail,
        )

        interpreter.set_tensor(
            input_detail["index"],
            quantized_sample,
        )

        interpreter.invoke()

        output = interpreter.get_tensor(
            output_detail["index"]
        )

        predictions.append(int(np.argmax(output[0])))

    predictions = np.array(predictions)

    accuracy = accuracy_score(y_test, predictions)

    print("\n========== INT8 RESULTS ==========")
    print("Test samples:", len(y_test))
    print(f"Accuracy: {accuracy:.6f}")
    print(f"Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=np.arange(6),
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0,
        )
    )

    return accuracy


# ============================================================
# MAIN
# ============================================================

def main():
    print("TensorFlow:", tf.__version__)
    print("Starting safe INT8 conversion...")

    check_files()

    protected_files = [
        MODEL_PATH,
        MEAN_PATH,
        STD_PATH,
    ]

    original_hashes = {
        path: sha256(path)
        for path in protected_files
    }

    print("\nLoading original FP32 model...")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )

    if tuple(model.input_shape[1:]) != (128, 9):
        raise ValueError(
            f"Unexpected model input shape: {model.input_shape}"
        )

    if model.output_shape[-1] != 6:
        raise ValueError(
            f"Unexpected model output shape: {model.output_shape}"
        )

    mean = np.load(MEAN_PATH)
    std = np.load(STD_PATH)

    print("Original model input:", model.input_shape)
    print("Original model output:", model.output_shape)

    print("\nLoading official UCI HAR datasets...")

    X_train, y_train = load_split("train")
    X_test, y_test = load_split("test")

    X_train_norm = normalize_data(X_train, mean, std)
    X_test_norm = normalize_data(X_test, mean, std)

    del X_train

    # Verify FP32 reference using same test data.
    print("\nEvaluating original FP32 model...")

    fp32_probabilities = model.predict(
        X_test_norm,
        batch_size=64,
        verbose=1,
    )

    fp32_predictions = np.argmax(
        fp32_probabilities,
        axis=1,
    )

    fp32_accuracy = accuracy_score(
        y_test,
        fp32_predictions,
    )

    print(f"FP32 accuracy: {fp32_accuracy * 100:.2f}%")
    print(
        "Previously verified accuracy:",
        f"{EXPECTED_FP32_ACCURACY * 100:.2f}%",
    )

    if abs(fp32_accuracy - EXPECTED_FP32_ACCURACY) > 1e-5:
        raise RuntimeError(
            "FP32 reference differs from previous verified result. "
            "Stopping conversion."
        )

    representative_dataset = build_representative_samples(
        X_train_norm,
        y_train,
    )

    del X_train_norm

    # Full integer quantization.
    print("\nConverting model to full INT8...")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset

    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
    ]

    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model = converter.convert()

    print("Conversion completed.")
    print("Converted model bytes:", len(tflite_model))
    print(
        "Converted model size:",
        f"{len(tflite_model) / 1024:.2f} KiB",
    )

    # Test converted model before saving.
    int8_accuracy = evaluate_int8(
        tflite_model,
        X_test_norm,
        y_test,
    )

    delta = (int8_accuracy - fp32_accuracy) * 100

    print("\n========== FP32 vs INT8 ==========")
    print(f"FP32 accuracy: {fp32_accuracy * 100:.2f}%")
    print(f"INT8 accuracy: {int8_accuracy * 100:.2f}%")
    print(f"Accuracy change: {delta:+.2f} percentage points")

    # Save only new artifact. Never overwrite original files.
    OUTPUT_PATH.write_bytes(tflite_model)

    print("\nNew model saved:")
    print(OUTPUT_PATH)
    print("File size:", f"{OUTPUT_PATH.stat().st_size / 1024:.2f} KiB")

    # Verify protected files remain byte-for-byte unchanged.
    print("\n========== ORIGINAL FILE INTEGRITY ==========")

    for path, old_hash in original_hashes.items():
        new_hash = sha256(path)
        unchanged = old_hash == new_hash

        print(
            f"{path.name}:",
            "UNCHANGED" if unchanged else "MODIFIED",
        )

        if not unchanged:
            raise RuntimeError(
                f"Protected file changed: {path}"
            )

    print("\nINT8 conversion and evaluation completed.")
    print("Original model and normalization files remain unchanged.")


if __name__ == "__main__":
    main()
