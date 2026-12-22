"""Export trained YOHO v1.0 models (`YOHODetectorNet` & `GraspErgonomicsNet`) to single-file ONNX.

Exports:
  1. Stage-1 Detector (`yoho_det.onnx`, opset 18):
       Input : `image` `(B, 3, 384, 384)`
       Output: `detections` `(B, 3024, 6)` `[x1, y1, x2, y2, hand_score, device_score]`
  2. Stage-2 SimCC + MyoHand Biomechanics (`yoho_biomech.onnx`, opset 18):
       Input : `image` `(B, 3, 256, 256)`
       Outputs:
         - `scores`       : `(B, 6)` in `[0, 10]`
         - `muscle_mvc`   : `(B, 6)` in `[0, 100]`
         - `joint_strain` : `(B, 21)` in `[0, 1]`
         - `joints_2d`    : `(B, 21, 2)` in `[0, 1]`
         - `joints_3d`    : `(B, 21, 3)` wrist-centered palm-normalized 3D
         - `hand_meta`    : `(B, 2)` `[hand_presence, is_right_hand]` in `[0, 1]`
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

from .detector import DET_BACKBONE, DET_IMG_SIZE, YOHODetectorNet
from .model import DEFAULT_BACKBONE, POSE_IMG_SIZE, GraspErgonomicsNet


def _repack_single_file_onnx(output_path: Path) -> None:
    try:
        import onnx  # type: ignore

        data_file = output_path.with_name(output_path.name + ".data")
        if data_file.exists():
            onnx_model = onnx.load(str(output_path), load_external_data=True)
            onnx.save_model(onnx_model, str(output_path), save_as_external_data=False)
            data_file.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[ONNX] Note: external data check ({exc})")


class _BiomechOnnxWrapper(nn.Module):
    def __init__(self, model: GraspErgonomicsNet) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, image: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(image)
        return (
            out["scores"],
            out["muscle_mvc"],
            out["joint_strain"],
            out["joints_2d"],
            out["joints_3d"],
            out["hand_meta"],
        )


def export_detector_to_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    opset: int = 18,
) -> Path:
    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    backbone = ckpt.get("backbone_name", DET_BACKBONE)
    fpn_dim = int(ckpt.get("fpn_dim", 96))
    img_size = int(ckpt.get("img_size", DET_IMG_SIZE))

    model = YOHODetectorNet(backbone_name=backbone, pretrained=False, fpn_dim=fpn_dim, img_size=img_size)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    total_params, _ = model.count_parameters()

    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    with torch.no_grad():
        pt_dets = model(dummy)

    import inspect

    export_kwargs = dict(
        input_names=["image"],
        output_names=["detections"],
        dynamic_axes={"image": {0: "batch"}, "detections": {0: "batch"}},
        opset_version=opset,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, dummy, str(output_path), **export_kwargs)
    _repack_single_file_onnx(output_path)
    mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[ONNX-Det] Exported {output_path} ({mb:.2f} MB | {total_params / 1e6:.2f}M params)")

    import onnxruntime as ort  # type: ignore

    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_dets = sess.run(None, {"image": dummy.numpy()})[0]
    diff = float(np.max(np.abs(pt_dets.numpy() - ort_dets)))
    for _ in range(3):
        sess.run(None, {"image": dummy.numpy()})
    t0 = time.perf_counter()
    for _ in range(20):
        sess.run(None, {"image": dummy.numpy()})
    ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    print(f"[ONNX-Det] Verified CPU match (max_abs_diff={diff:.2e}) | CPU latency={ms:.1f} ms/img")
    return output_path


def export_to_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    quantize_int8: bool = False,
    opset: int = 18,
) -> Path:
    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    backbone = ckpt.get("backbone_name", DEFAULT_BACKBONE)
    head_dim = int(ckpt.get("head_dim", 128))
    num_scores = int(ckpt.get("num_scores", 6))
    img_size = int(ckpt.get("img_size", POSE_IMG_SIZE))
    spatial_size = int(ckpt.get("spatial_size", 64))
    simcc_bins = int(ckpt.get("simcc_bins", 512))

    model = GraspErgonomicsNet(
        backbone_name=backbone,
        pretrained=False,
        head_dim=head_dim,
        num_scores=num_scores,
        spatial_size=spatial_size,
        simcc_bins=simcc_bins,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    total_params, _ = model.count_parameters()

    wrapper = _BiomechOnnxWrapper(model).eval()
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    with torch.no_grad():
        pt_outs = wrapper(dummy)

    import inspect

    output_names = ["scores", "muscle_mvc", "joint_strain", "joints_2d", "joints_3d", "hand_meta"]
    export_kwargs = dict(
        input_names=["image"],
        output_names=output_names,
        dynamic_axes={"image": {0: "batch"}, **{k: {0: "batch"} for k in output_names}},
        opset_version=opset,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, dummy, str(output_path), **export_kwargs)
    _repack_single_file_onnx(output_path)
    fp32_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[ONNX-Biomech] Exported {output_path} ({fp32_mb:.2f} MB | {total_params / 1e6:.2f}M params)")

    import onnxruntime as ort  # type: ignore

    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_in = {"image": dummy.numpy()}
    ort_outs = sess.run(None, ort_in)
    max_diff = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pt_outs, ort_outs))

    for _ in range(3):
        sess.run(None, ort_in)
    t0 = time.perf_counter()
    for _ in range(20):
        sess.run(None, ort_in)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    print(f"[ONNX-Biomech] Verified CPU match (max_abs_diff={max_diff:.2e}) | CPU latency={avg_ms:.1f} ms/crop")

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore

        int8_path = output_path.with_name(output_path.stem + "_int8.onnx")
        quantize_dynamic(model_input=str(output_path), model_output=str(int8_path), weight_type=QuantType.QUInt8)
        print(f"[ONNX-INT8] Saved {int8_path} ({int8_path.stat().st_size / (1024 * 1024):.2f} MB)")

    return output_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export YOHO v1.0 checkpoints to ONNX")
    p.add_argument("--kind", choices=["biomech", "det"], default="biomech")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--quantize-int8", action="store_true")
    p.add_argument("--opset", type=int, default=18)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    default_name = "yoho_det.onnx" if args.kind == "det" else "yoho_biomech.onnx"
    out = args.output or str(Path(args.checkpoint).with_name(default_name))
    if args.kind == "det":
        export_detector_to_onnx(args.checkpoint, out, opset=args.opset)
    else:
        export_to_onnx(args.checkpoint, out, quantize_int8=args.quantize_int8, opset=args.opset)
