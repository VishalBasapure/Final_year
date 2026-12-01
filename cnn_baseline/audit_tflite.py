
from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import Counter
from typing import Any

import numpy as np
import tensorflow as tf


# ============================================================
# CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "har_cnn_int8.tflite"
REPORT_PATH = SCRIPT_DIR / "tflite_audit_report.json"

EXPECTED_INPUT_SHAPE = (1, 128, 9)
EXPECTED_OUTPUT_SHAPE = (1, 6)

EXPECTED_INPUT_DTYPE = np.int8
EXPECTED_OUTPUT_DTYPE = np.int8

# This is a reporting threshold, not a hardware limit.
LARGE_TENSOR_WARNING_BYTES = 100 * 1024


# ============================================================
# HELPERS
# ============================================================

def tensor_bytes(detail: dict[str, Any]) -> int:
    """Return tensor storage size from its concrete allocated shape."""
    shape = np.asarray(detail["shape"], dtype=np.int64)

    if shape.size == 0:
        return int(np.dtype(detail["dtype"]).itemsize)

    if np.any(shape < 0):
        return 0

    elements = int(np.prod(shape, dtype=np.int64))
    return elements * np.dtype(detail["dtype"]).itemsize


def json_safe(value: Any) -> Any:
    """Convert NumPy values into JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


def quantization_info(detail: dict[str, Any]) -> dict[str, Any]:
    params = detail.get("quantization_parameters", {})

    return {
        "legacy_scale_zero_point": detail.get("quantization"),
        "scales": np.asarray(
            params.get("scales", [])
        ).tolist(),
        "zero_points": np.asarray(
            params.get("zero_points", [])
        ).tolist(),
        "quantized_dimension": int(
            params.get("quantized_dimension", 0)
        ),
    }


def get_operator_versions(model_bytes: bytes):
    from tensorflow.lite.python import schema_py_generated as schema_fb

    model = schema_fb.Model.GetRootAsModel(model_bytes, 0)

    builtin_names = {
        value: name
        for name, value in vars(schema_fb.BuiltinOperator).items()
        if name.isupper() and isinstance(value, int)
    }

    operator_codes = []

    for i in range(model.OperatorCodesLength()):
        code = model.OperatorCodes(i)

        builtin_code = max(
            code.BuiltinCode(),
            code.DeprecatedBuiltinCode(),
        )

        operator_codes.append({
            "operator": builtin_names.get(
                builtin_code,
                f"BUILTIN_{builtin_code}",
            ),
            "builtin_code": int(builtin_code),
            "version": int(code.Version()),
            "custom_code": (
                code.CustomCode().decode("utf-8")
                if code.CustomCode()
                else None
            ),
        })

    subgraph = model.Subgraphs(0)
    execution_operators = []

    for i in range(subgraph.OperatorsLength()):
        operator = subgraph.Operators(i)
        opcode_index = operator.OpcodeIndex()

        opcode = operator_codes[opcode_index]

        execution_operators.append({
            "execution_index": i,
            **opcode,
        })

    return execution_operators


# ============================================================
# MODEL LOAD
# ============================================================

def load_interpreter():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"INT8 model not found: {MODEL_PATH}"
        )

    interpreter = tf.lite.Interpreter(
        model_path=str(MODEL_PATH),
        num_threads=1,
    )

    interpreter.allocate_tensors()

    return interpreter


# ============================================================
# INPUT / OUTPUT AUDIT
# ============================================================

def audit_io(interpreter):
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()

    print("\n========== INPUT / OUTPUT AUDIT ==========")

    if len(inputs) != 1:
        raise RuntimeError(
            f"Expected one model input, found {len(inputs)}"
        )

    if len(outputs) != 1:
        raise RuntimeError(
            f"Expected one model output, found {len(outputs)}"
        )

    input_detail = inputs[0]
    output_detail = outputs[0]

    print("\nINPUT")
    print("Name:", input_detail["name"])
    print("Shape:", input_detail["shape"].tolist())
    print("Shape signature:", input_detail["shape_signature"].tolist())
    print("Dtype:", input_detail["dtype"])
    print("Quantization:", quantization_info(input_detail))

    print("\nOUTPUT")
    print("Name:", output_detail["name"])
    print("Shape:", output_detail["shape"].tolist())
    print("Shape signature:", output_detail["shape_signature"].tolist())
    print("Dtype:", output_detail["dtype"])
    print("Quantization:", quantization_info(output_detail))

    input_ok = (
        tuple(input_detail["shape"]) == EXPECTED_INPUT_SHAPE
        and input_detail["dtype"] == EXPECTED_INPUT_DTYPE
    )

    output_ok = (
        tuple(output_detail["shape"]) == EXPECTED_OUTPUT_SHAPE
        and output_detail["dtype"] == EXPECTED_OUTPUT_DTYPE
    )

    print("\nInput contract:", "PASS" if input_ok else "FAIL")
    print("Output contract:", "PASS" if output_ok else "FAIL")

    if not input_ok or not output_ok:
        raise RuntimeError(
            "Model input/output contract does not match expected INT8 contract."
        )

    return input_detail, output_detail


# ============================================================
# OPERATOR AUDIT
# ============================================================

def audit_operators(interpreter, model_bytes: bytes):
    print("\n========== OPERATOR AUDIT ==========")

    operator_details = interpreter._get_ops_details()
    operator_versions = get_operator_versions(model_bytes)

    operator_counts = Counter()
    operator_rows = []

    for index, detail in enumerate(operator_details):
        name = detail["op_name"]
        operator_counts[name] += 1

        row = {
            "execution_index": index,
            "operator": name,
            "inputs": np.asarray(detail["inputs"]).tolist(),
            "outputs": np.asarray(detail["outputs"]).tolist(),
        }

        operator_rows.append(row)

        print(
            f"{index:02d}. {name:<24} "
            f"inputs={row['inputs']} "
            f"outputs={row['outputs']}"
        )

    print("\nOperator counts:")

    for name, count in sorted(operator_counts.items()):
        print(f"{name}: {count}")

    print("\nFlatBuffer operator codes and versions:")

    if operator_versions:
        for item in operator_versions:
            print(
                f"{item['operator']}: "
                f"version={item['version']}, "
                f"code={item['builtin_code']}"
            )
    else:
        print("Operator version details unavailable.")

    return operator_rows, operator_versions, dict(operator_counts)


# ============================================================
# TENSOR MEMORY AUDIT
# ============================================================

def audit_tensors(interpreter):
    print("\n========== TENSOR MEMORY AUDIT ==========")

    details = interpreter.get_tensor_details()

    rows = []
    total_bytes = 0
    largest_bytes = 0

    for detail in details:
        size = tensor_bytes(detail)

        total_bytes += size
        largest_bytes = max(largest_bytes, size)

        row = {
            "index": int(detail["index"]),
            "name": detail["name"],
            "shape": np.asarray(detail["shape"]).tolist(),
            "dtype": str(np.dtype(detail["dtype"])),
            "bytes": size,
            "quantization": quantization_info(detail),
            "is_variable": bool(detail.get("is_variable", False)),
        }

        rows.append(row)

        print(
            f"Tensor {row['index']:03d} | "
            f"{row['dtype']:<8} | "
            f"shape={row['shape']} | "
            f"size={size:>8} bytes | "
            f"{row['name']}"
        )

        if size >= LARGE_TENSOR_WARNING_BYTES:
            print("  WARNING: Large tensor.")

    print("\nTensor count:", len(rows))
    print("Sum of tensor storage:", total_bytes, "bytes")
    print("Sum of tensor storage:", f"{total_bytes / 1024:.2f} KiB")
    print("Largest tensor:", largest_bytes, "bytes")

    print(
        "\nNOTE: Sum of tensor sizes is not exact TFLite Micro "
        "tensor arena requirement."
    )

    return rows, total_bytes, largest_bytes


# ============================================================
# FLATBUFFER ANALYSIS
# ============================================================

def analyze_flatbuffer():
    print("\n========== TFLITE ANALYZER ==========")

    try:
        tf.lite.experimental.Analyzer.analyze(
            model_path=str(MODEL_PATH)
        )
        return True

    except Exception as exc:
        print("Analyzer failed:")
        print(f"{type(exc).__name__}: {exc}")
        return False


# ============================================================
# REPORT
# ============================================================

def main():
    print("TensorFlow:", tf.__version__)
    print("Model:", MODEL_PATH)
    print("Model size:", MODEL_PATH.stat().st_size, "bytes")

    model_bytes = MODEL_PATH.read_bytes()

    if len(model_bytes) < 8:
        raise RuntimeError("Model file is too small.")

    if model_bytes[4:8] != b"TFL3":
        raise RuntimeError(
            "Invalid TFLite FlatBuffer identifier."
        )

    print("FlatBuffer identifier: TFL3")
    print("FlatBuffer check: PASS")

    interpreter = load_interpreter()

    input_detail, output_detail = audit_io(interpreter)

    operator_rows, operator_versions, operator_counts = (
        audit_operators(interpreter, model_bytes)
    )

    tensor_rows, total_tensor_bytes, largest_tensor_bytes = (
        audit_tensors(interpreter)
    )

    analyzer_ok = analyze_flatbuffer()

    report = {
        "tensorflow_version": tf.__version__,
        "model_path": str(MODEL_PATH),
        "model_size_bytes": MODEL_PATH.stat().st_size,
        "flatbuffer_identifier": "TFL3",
        "input": {
            "name": input_detail["name"],
            "shape": np.asarray(input_detail["shape"]).tolist(),
            "dtype": str(input_detail["dtype"]),
            "quantization": quantization_info(input_detail),
        },
        "output": {
            "name": output_detail["name"],
            "shape": np.asarray(output_detail["shape"]).tolist(),
            "dtype": str(output_detail["dtype"]),
            "quantization": quantization_info(output_detail),
        },
        "operators": operator_rows,
        "operator_versions": operator_versions,
        "operator_counts": operator_counts,
        "tensors": tensor_rows,
        "tensor_count": len(tensor_rows),
        "sum_tensor_storage_bytes": total_tensor_bytes,
        "largest_tensor_bytes": largest_tensor_bytes,
        "analyzer_completed": analyzer_ok,
        "tflite_micro_compatibility": (
            "NOT VERIFIED: compare operators and versions "
            "against selected TFLite Micro runtime."
        ),
        "arena_requirement": (
            "NOT MEASURED: requires TFLite Micro recording allocator "
            "or target-side arena measurement."
        ),
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== AUDIT SUMMARY ==========")
    print("Model size:", MODEL_PATH.stat().st_size, "bytes")
    print("Operators:", len(operator_rows))
    print("Tensors:", len(tensor_rows))
    print("Tensor storage sum:", total_tensor_bytes, "bytes")
    print("Analyzer completed:", analyzer_ok)
    print("Report saved:", REPORT_PATH)

    print("\nAudit completed. Original model files were not modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nAUDIT FAILED")
        print(f"{type(exc).__name__}: {exc}")
        sys.exit(1)
