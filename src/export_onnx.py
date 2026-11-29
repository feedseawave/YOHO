"""Export trained GraspErgonomicsNet (.pt) to CPU-ready ONNX (.onnx) + optional INT8 quantization.

Example:
    python -m src.export_onnx \
        --checkpoint outputs/convnext_pico_0_10/best_model.pt \
        --output outputs/convnext_pico_0_10/grasp_ergonomics.onnx \
        --quantize-int8
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

from .model import DEFAULT_BACKBONE, GraspErgonomicsNet


class _OnnxWrapper(nn.Module):
    """Wraps GraspErgonomicsNet to return a clean tuple of tensors for ONNX export."""

    def __init__(self, model: GraspErgonomicsNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(image)
        return out["scores"], out["joint_strain"], out["joints_2d"]


def export_to_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    quantize_int8: bool = False,
    opset: int = 17,
) -> Path:
    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    backbone = ckpt.get("backbone_name", DEFAULT_BACKBONE)
    head_dim = int(ckpt.get("head_dim", 128))
    num_scores = int(ckpt.get("num_scores", 6))
    img_size = int(ckpt.get("img_size", 224))

    model = GraspErgonomicsNet(backbone_name=backbone, pretrained=False, head_dim=head_dim, num_scores=num_scores)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    total_params, _ = model.count_parameters()

    wrapper = _OnnxWrapper(model).eval()
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    with torch.no_grad():
        pt_scores, pt_strain, pt_2d = wrapper(dummy)

    torch.onnx.export(
        wrapper,
        dummy,
        str(output_path),
        input_names=["image"],
        output_names=["scores", "joint_strain", "joints_2d"],
        dynamic_axes={"image": {0: "batch"}, "scores": {0: "batch"}, "joint_strain": {0: "batch"}, "joints_2d": {0: "batch"}},
        opset_version=opset,
        do_constant_folding=True,
    )
    # Repack into a single self-contained .onnx file (no separate .onnx.data file to misplace!)
    try:
        import onnx  # type: ignore

        data_file = output_path.with_name(output_path.name + ".data")
        if data_file.exists():
            onnx_model = onnx.load(str(output_path), load_external_data=True)
            onnx.save_model(onnx_model, str(output_path), save_as_external_data=False)
            data_file.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[ONNX] Note: kept external data layout ({exc})")

    fp32_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[ONNX] Exported {output_path} ({fp32_mb:.2f} MB | {total_params / 1e6:.2f}M params | backbone={backbone})")

    # Verify numerical accuracy & benchmark CPU inference speed via onnxruntime
    try:
        import onnxruntime as ort  # type: ignore

        sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        ort_in = {"image": dummy.numpy()}
        ort_scores, ort_strain, ort_2d = sess.run(None, ort_in)

        max_diff = max(
            float(np.max(np.abs(pt_scores.numpy() - ort_scores))),
            float(np.max(np.abs(pt_strain.numpy() - ort_strain))),
            float(np.max(np.abs(pt_2d.numpy() - ort_2d))),
        )
        # Warmup + benchmark 20 runs on CPU
        for _ in range(3):
            sess.run(None, ort_in)
        t0 = time.perf_counter()
        for _ in range(20):
            sess.run(None, ort_in)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        print(f"[ONNX] Verified CPU match (max_abs_diff={max_diff:.2e}) | CPU latency={avg_ms:.1f} ms/img")

        if quantize_int8:
            from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore

            int8_path = output_path.with_name(output_path.stem + "_int8.onnx")
            quantize_dynamic(
                model_input=str(output_path),
                model_output=str(int8_path),
                weight_type=QuantType.QUInt8,
            )
            int8_mb = int8_path.stat().st_size / (1024 * 1024)
            sess_q = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
            q_scores, _, _ = sess_q.run(None, ort_in)
            q_diff = float(np.max(np.abs(pt_scores.numpy() - q_scores)))
            for _ in range(3):
                sess_q.run(None, ort_in)
            t0 = time.perf_counter()
            for _ in range(20):
                sess_q.run(None, ort_in)
            q_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
            print(f"[ONNX-INT8] Saved {int8_path} ({int8_mb:.2f} MB | score_diff={q_diff:.3f} | CPU={q_ms:.1f} ms/img)")
    except ImportError:
        print("[ONNX] onnxruntime not installed; skipping numerical verify / CPU benchmark.")

    return output_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export GraspErgonomicsNet checkpoint to ONNX")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    p.add_argument("--output", type=str, default=None, help="Output .onnx path")
    p.add_argument("--quantize-int8", action="store_true", help="Also emit dynamic INT8 quantized .onnx")
    p.add_argument("--opset", type=int, default=17)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    out = args.output or str(Path(args.checkpoint).with_name("grasp_ergonomics.onnx"))
    export_to_onnx(args.checkpoint, out, quantize_int8=args.quantize_int8, opset=args.opset)
