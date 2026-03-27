"""INT8 quantization for ONNX model.

Applies dynamic quantization to reduce model size by ~4x
while maintaining accuracy within acceptable bounds.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def quantize_model(
    input_path: str,
    output_path: str,
    per_channel: bool = True,
    reduce_range: bool = True,
) -> str:
    """Quantize ONNX model to INT8.

    Args:
        input_path: Path to full-precision ONNX model.
        output_path: Path for quantized output.
        per_channel: Use per-channel quantization.
        reduce_range: Reduce range for better accuracy on some hardware.

    Returns:
        Path to quantized model.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Quantizing {input_path} → {output_path}")
    quantize_dynamic(
        model_input=input_path,
        model_output=output_path,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        reduce_range=reduce_range,
    )

    # Report size reduction
    orig_size = Path(input_path).stat().st_size / (1024 * 1024)
    quant_size = Path(output_path).stat().st_size / (1024 * 1024)
    reduction = (1 - quant_size / orig_size) * 100

    logger.info(f"Original: {orig_size:.1f} MB → Quantized: {quant_size:.1f} MB ({reduction:.1f}% reduction)")

    # Validate quantized model
    _validate_quantized(input_path, output_path)

    return output_path


def _validate_quantized(original_path: str, quantized_path: str, num_samples: int = 10):
    """Compare outputs of original and quantized models."""
    import onnxruntime as ort

    orig_session = ort.InferenceSession(original_path, providers=["CPUExecutionProvider"])
    quant_session = ort.InferenceSession(quantized_path, providers=["CPUExecutionProvider"])

    # Detect input names from the model
    orig_inputs = {inp.name for inp in orig_session.get_inputs()}
    max_diffs = {}

    for _ in range(num_samples):
        feed = {"input_ids": np.random.randint(1, 49000, size=(1, 128)).astype(np.int64)}
        if "attention_mask" in orig_inputs:
            feed["attention_mask"] = np.ones((1, 128), dtype=np.int64)
        if "position_ids" in orig_inputs:
            feed["position_ids"] = np.arange(128, dtype=np.int64).reshape(1, -1)

        orig_out = orig_session.run(None, feed)
        quant_out = quant_session.run(None, feed)

        for i, (o, q) in enumerate(zip(orig_out, quant_out)):
            key = f"output_{i}"
            diff = np.abs(o - q).max()
            max_diffs[key] = max(max_diffs.get(key, 0.0), diff)

    diff_str = ", ".join(f"{k}={v:.4f}" for k, v in max_diffs.items())
    logger.info(f"Quantization validation - Max diffs: {diff_str}")

    if any(v > 0.5 for v in max_diffs.values()):
        logger.warning("Quantization introduced significant accuracy loss!")
    else:
        logger.info("Quantization validation passed!")


def main():
    parser = argparse.ArgumentParser(description="Quantize ONNX model to INT8")
    parser.add_argument("--input", required=True, help="Input ONNX model path")
    parser.add_argument("--output", default=None, help="Output path (default: model_q8.onnx)")
    parser.add_argument("--no-per-channel", action="store_true")
    parser.add_argument("--no-reduce-range", action="store_true")
    args = parser.parse_args()

    output = args.output or str(Path(args.input).parent / "model_q8.onnx")

    quantize_model(
        input_path=args.input,
        output_path=output,
        per_channel=not args.no_per_channel,
        reduce_range=not args.no_reduce_range,
    )


if __name__ == "__main__":
    main()
