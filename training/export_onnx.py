"""Export trained LSD-Detector model to ONNX format.

Uses a two-step approach:
1. Export Qwen2 encoder via optimum (which handles RoPE/custom ops properly)
2. Export classification heads as a separate ONNX graph
3. Combine into a single inference-ready model

Alternatively, exports the full model by saving weights and using
optimum's ORTModelForFeatureExtraction as the base.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def export_to_onnx(
    checkpoint_path: str,
    output_dir: str,
    base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    max_seq_length: int = 128,
    num_languages: int = 25,
    num_emotions: int = 7,
    hidden_dim: int = 256,
    dropout: float = 0.1,
) -> str:
    """Export model in two stages: encoder ONNX + heads as numpy.

    Since Qwen2's RoPE embeddings can't be traced by torch.onnx.export,
    we save the full model's state and create a lightweight inference
    wrapper that loads via ONNX for the encoder + numpy for the heads.

    For production deployment, use optimum-cli:
        optimum-cli export onnx --model <model_path> <output_dir>
    then manually add the classification heads.

    For now, we export the classification heads separately and provide
    an inference script that combines them.
    """
    from model.multitask_head import LSDMultiTaskModel

    logger.info(f"Loading checkpoint from {checkpoint_path}")

    model = LSDMultiTaskModel(
        base_model_name=base_model_name,
        num_languages=num_languages,
        num_emotions=num_emotions,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )

    ckpt_path = Path(checkpoint_path)
    if (ckpt_path / "pytorch_model.bin").exists():
        state_dict = torch.load(ckpt_path / "pytorch_model.bin", map_location="cpu")
        model.load_state_dict(state_dict, strict=False)
    elif (ckpt_path / "model.safetensors").exists():
        from safetensors.torch import load_file
        state_dict = load_file(ckpt_path / "model.safetensors")
        model.load_state_dict(state_dict, strict=False)

    if hasattr(model.encoder, "merge_and_unload"):
        logger.info("Merging LoRA weights into base model")
        model.encoder = model.encoder.merge_and_unload()

    model.eval()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Step 1: Save merged encoder as a HuggingFace model for optimum export
    encoder_path = out_path / "encoder_hf"
    logger.info(f"Saving merged encoder to {encoder_path}")
    model.encoder.save_pretrained(encoder_path)

    # Also save tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer.save_pretrained(encoder_path)

    # Step 2: Export encoder to ONNX using optimum
    onnx_encoder_path = out_path / "encoder_onnx"
    logger.info(f"Exporting encoder to ONNX via optimum: {onnx_encoder_path}")
    try:
        from optimum.onnxruntime import ORTModelForFeatureExtraction

        ort_model = ORTModelForFeatureExtraction.from_pretrained(
            encoder_path, export=True
        )
        ort_model.save_pretrained(onnx_encoder_path)
        logger.info("Encoder ONNX export successful via optimum")
    except Exception as e:
        logger.warning(f"Optimum export failed: {e}")
        logger.info("Falling back to optimum-cli export...")
        import subprocess
        result = subprocess.run(
            ["optimum-cli", "export", "onnx",
             "--model", str(encoder_path),
             str(onnx_encoder_path)],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            logger.error(f"Export failed: {result.stderr}")
            raise RuntimeError("ONNX export failed")

    # Step 3: Save classification heads as separate ONNX models
    logger.info("Exporting classification heads...")

    # Export each head as a simple model
    for head_name, head_module in [
        ("eou_head", model.eou_head),
        ("lid_head", model.lid_head),
        ("emotion_head", model.emotion_head),
    ]:
        head_module.eval()
        encoder_dim = model.encoder.config.hidden_size
        dummy_hidden = torch.randn(1, encoder_dim)

        head_path = str(out_path / f"{head_name}.onnx")
        torch.onnx.export(
            head_module,
            (dummy_hidden,),
            head_path,
            opset_version=14,
            input_names=["hidden_state"],
            output_names=["logits"],
        )
        logger.info(f"  Exported {head_name}: {head_path}")

    # Step 4: Save config for inference
    config = {
        "base_model": base_model_name,
        "num_languages": num_languages,
        "num_emotions": num_emotions,
        "hidden_dim": hidden_dim,
        "max_seq_length": max_seq_length,
        "encoder_onnx_dir": "encoder_onnx",
        "eou_head_onnx": "eou_head.onnx",
        "lid_head_onnx": "lid_head.onnx",
        "emotion_head_onnx": "emotion_head.onnx",
    }
    with open(out_path / "lsd_config.json", "w") as f:
        json.dump(config, f, indent=2)

    # Step 5: Also save the full PyTorch model for reference
    full_model_path = out_path / "full_model.pt"
    torch.save(model.state_dict(), full_model_path)
    logger.info(f"Full model state saved: {full_model_path}")

    # Report sizes
    total_size = 0
    for p in out_path.rglob("*.onnx"):
        size_mb = p.stat().st_size / (1024 * 1024)
        total_size += size_mb
        logger.info(f"  {p.name}: {size_mb:.1f} MB")
    logger.info(f"Total ONNX size: {total_size:.1f} MB")

    return str(out_path)


def main():
    parser = argparse.ArgumentParser(description="Export LSD-Detector to ONNX")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="export")
    parser.add_argument("--config", default=None)
    parser.add_argument("--max-seq-length", type=int, default=128)
    args = parser.parse_args()

    base_model = "Qwen/Qwen2.5-0.5B-Instruct"
    num_languages = 25
    num_emotions = 7
    hidden_dim = 256
    dropout = 0.1

    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)
        base_model = config.get("base_model", base_model)
        heads = config.get("heads", {})
        num_languages = heads.get("num_languages", num_languages)
        num_emotions = heads.get("num_emotions", num_emotions)
        hidden_dim = heads.get("hidden_dim", hidden_dim)
        dropout = heads.get("dropout", dropout)

    export_to_onnx(
        checkpoint_path=args.checkpoint,
        output_dir=args.output,
        base_model_name=base_model,
        max_seq_length=args.max_seq_length,
        num_languages=num_languages,
        num_emotions=num_emotions,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )


if __name__ == "__main__":
    main()
