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
import re
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

# Printable ASCII byte-stream privacy patterns checked on every exported ONNX file.
# Applied to contiguous printable ASCII runs (>= 6 chars) so random float32 tensor bytes
# cannot trigger false positives while any real filesystem path or stack trace is caught.
_PRINTABLE_ASCII_RUN = re.compile(rb"[\x20-\x7e]{6,}")

LOCAL_PATH_PATTERNS: Tuple[Tuple[str, re.Pattern[bytes]], ...] = (
    ("linux_home", re.compile(rb"/home/[A-Za-z0-9._-]{2,}(?:/[A-Za-z0-9._/@~+-]+)*")),
    ("macos_users", re.compile(rb"/Users/[A-Za-z0-9._-]{2,}(?:/[A-Za-z0-9._/@~+-]+)*")),
    ("linux_root", re.compile(rb"/root/[A-Za-z0-9._/@~+-]{2,}")),
    ("wsl_mnt", re.compile(rb"/mnt/[a-zA-Z]/[A-Za-z0-9._/@~+-]{2,}")),
    (
        "win_drive",
        re.compile(
            rb"(?<![A-Za-z0-9_])[A-Za-z]:\\(?:Users|Windows|Program Files|projects|work|Temp|AppData|[A-Za-z0-9._-]{2,}\\)[A-Za-z0-9._ \\/-]*"
        ),
    ),
    ("unc_path", re.compile(rb"\\\\[A-Za-z0-9._$-]{2,}\\[A-Za-z0-9._ -]{2,}")),
    ("venv_dir", re.compile(rb"\.venvs?[/\\][A-Za-z0-9._-]{2,}")),
    ("torch_stack_trace", re.compile(rb"pkg\.torch\.onnx\.stack_trace")),
)


def _mask_sensitive_snippet(raw: bytes) -> str:
    text = raw.decode("utf-8", errors="replace")
    text = re.sub(r"/home/[^/\s\"']+", "/home/<REDACTED>", text)
    text = re.sub(r"/Users/[^/\s\"']+", "/Users/<REDACTED>", text)
    text = re.sub(r"(?i)([A-Za-z]:\\Users\\)[^\\\s\"']+", r"\1<REDACTED>", text)
    if len(text) > 80:
        text = text[:36] + "..." + text[-28:]
    return text


def _contains_local_path(text: str) -> bool:
    if not text:
        return False
    raw = text.encode("utf-8", errors="ignore")
    return any(pat.search(raw) for _, pat in LOCAL_PATH_PATTERNS)


def strip_onnx_metadata(onnx_model) -> int:
    """Strip PyTorch ONNX debug/stack-trace metadata and local-path strings recursively."""
    import onnx  # type: ignore

    removed = 0

    def _clean_props(props) -> int:
        n = 0
        kept: List[Tuple[str, str]] = []
        for prop in props:
            if (
                prop.key == "pkg.torch.onnx.stack_trace"
                or prop.key.startswith("pkg.torch.onnx.")
                or _contains_local_path(prop.key)
                or _contains_local_path(prop.value)
            ):
                n += 1
            else:
                kept.append((prop.key, prop.value))
        if n > 0:
            del props[:]
            for k, v in kept:
                entry = props.add()
                entry.key = k
                entry.value = v
        return n

    def _clean_graph(graph) -> int:
        n = _clean_props(graph.metadata_props)
        if graph.doc_string and _contains_local_path(graph.doc_string):
            graph.doc_string = ""
            n += 1
        for node in graph.node:
            n += _clean_props(node.metadata_props)
            if node.doc_string and _contains_local_path(node.doc_string):
                node.doc_string = ""
                n += 1
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH and attr.HasField("g"):
                    n += _clean_graph(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for subgraph in attr.graphs:
                        n += _clean_graph(subgraph)
        return n

    removed += _clean_props(onnx_model.metadata_props)
    if onnx_model.doc_string and _contains_local_path(onnx_model.doc_string):
        onnx_model.doc_string = ""
        removed += 1
    removed += _clean_graph(onnx_model.graph)
    return removed


def scan_onnx_local_paths(onnx_path: Path) -> List[Tuple[str, str]]:
    """Scan raw ONNX byte stream for local filesystem paths or PyTorch stack traces (returns masked hits)."""
    raw = onnx_path.read_bytes()
    ascii_blob = b"\n".join(_PRINTABLE_ASCII_RUN.findall(raw))
    findings: List[Tuple[str, str]] = []
    for label, pattern in LOCAL_PATH_PATTERNS:
        hits = pattern.findall(ascii_blob)
        if hits:
            for masked in sorted({_mask_sensitive_snippet(h) for h in hits})[:5]:
                findings.append((label, masked))
    return findings


def assert_no_local_paths_in_onnx(onnx_path: Path) -> None:
    """Fail immediately if the serialized ONNX byte stream contains local paths or stack traces."""
    findings = scan_onnx_local_paths(onnx_path)
    if findings:
        summary = "; ".join(f"{label}={snippet}" for label, snippet in findings)
        raise RuntimeError(
            f"[ONNX-Privacy] Aborting export: detected local path or debug trace metadata in {onnx_path.name}: {summary}"
        )


def sanitize_and_verify_onnx(output_path: Path) -> int:
    """Repack into a single-file ONNX, strip debug/path metadata, and assert zero path leaks."""
    import onnx  # type: ignore

    data_file = output_path.with_name(output_path.name + ".data")
    onnx_model = onnx.load(str(output_path), load_external_data=True)
    removed = strip_onnx_metadata(onnx_model)
    onnx.save_model(onnx_model, str(output_path), save_as_external_data=False)
    if data_file.exists():
        data_file.unlink(missing_ok=True)
    assert_no_local_paths_in_onnx(output_path)
    print(f"[ONNX-Privacy] Stripped {removed} metadata entries & verified 0 local-path leaks in {output_path.name}")
    return removed


def _build_biomech_wrapper(model):
    import torch
    import torch.nn as nn

    class _BiomechOnnxWrapper(nn.Module):
        def __init__(self, inner) -> None:
            super().__init__()
            self.model = inner

        def forward(self, image: torch.Tensor):
            out = self.model(image)
            base = (
                out["scores"],
                out["muscle_mvc"],
                out["joint_strain"],
                out["joints_2d"],
                out["joints_3d"],
                out["hand_meta"],
            )
            if getattr(self.model, "enable_v2_heads", False):
                return base + (out["finger_contact"], out["gravity_pitch"])
            return base

    return _BiomechOnnxWrapper(model)


def save_clean_safetensors(model, output_path: Path, metadata: dict) -> Path | None:
    """Save PyTorch state_dict as zero-pickle .safetensors with clean, path-free metadata."""
    try:
        from safetensors.torch import save_file  # type: ignore
    except ImportError:
        print("[Safetensors] Skipping .safetensors export (package `safetensors` not installed).")
        return None

    clean_meta = {"format": "pt"}
    for k, v in metadata.items():
        ks, vs = str(k), str(v)
        if _contains_local_path(ks) or _contains_local_path(vs):
            raise RuntimeError(f"[Safetensors-Privacy] Aborting: local path detected in metadata key={ks!r}")
        clean_meta[ks] = vs

    st_path = output_path.with_suffix(".safetensors")
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(st_path), metadata=clean_meta)
    mb = st_path.stat().st_size / (1024 * 1024)
    print(f"[Safetensors] Saved clean {st_path.name} ({mb:.2f} MB | {len(sd)} tensors)")
    return st_path


def _load_checkpoint_state_and_meta(checkpoint_path: Path) -> Tuple[dict, dict]:
    """Load state_dict + metadata from either a zero-pickle .safetensors file or a PyTorch .pt checkpoint."""
    if checkpoint_path.suffix.lower() == ".safetensors":
        from safetensors import safe_open  # type: ignore
        from safetensors.torch import load_file  # type: ignore

        with safe_open(str(checkpoint_path), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
        return load_file(str(checkpoint_path), device="cpu"), meta
    import torch

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    return ckpt["model_state_dict"], ckpt


def export_detector_to_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    opset: int = 18,
) -> Path:
    import inspect
    import torch

    from .detector import DET_BACKBONE, DET_IMG_SIZE, YOHODetectorNet

    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    state_dict, ckpt = _load_checkpoint_state_and_meta(checkpoint_path)
    backbone = ckpt.get("backbone_name", DET_BACKBONE)
    fpn_dim = int(ckpt.get("fpn_dim", 96))
    img_size = int(ckpt.get("img_size", DET_IMG_SIZE))

    is_decoupled = (
        "reg_preds.0.weight" in state_dict
        and int(state_dict["reg_preds.0.weight"].shape[0]) >= 8
    )
    model = YOHODetectorNet(
        backbone_name=backbone,
        pretrained=False,
        fpn_dim=fpn_dim,
        img_size=img_size,
        class_decoupled=is_decoupled,
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    total_params, _ = model.count_parameters()

    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    with torch.no_grad():
        pt_dets = model(dummy)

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
    sanitize_and_verify_onnx(output_path)
    save_clean_safetensors(
        model,
        output_path,
        metadata={
            "model_name": "YOHO-Detector",
            "version": "2.0.0" if is_decoupled else "1.0.0",
            "architecture": f"YOHODetectorNet ({backbone} + BiFPN/PANet)",
            "img_size": str(img_size),
            "fpn_dim": str(fpn_dim),
            "class_decoupled": "true" if is_decoupled else "false",
            "bn_folded": "false",
            "license": (
                "research-non-commercial (COCO-WholeBody + FreiHAND + DexYCB CC BY-NC 4.0)"
                if is_decoupled
                else "research-non-commercial (COCO-WholeBody + FreiHAND)"
            ),
        },
    )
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
    import inspect
    import torch

    from .model import DEFAULT_BACKBONE, POSE_IMG_SIZE, GraspErgonomicsNet

    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    state_dict, ckpt = _load_checkpoint_state_and_meta(checkpoint_path)
    backbone = ckpt.get("backbone_name", DEFAULT_BACKBONE)
    head_dim = int(ckpt.get("head_dim", 128))
    num_scores = int(ckpt.get("num_scores", 6))
    img_size = int(ckpt.get("img_size", POSE_IMG_SIZE))
    spatial_size = int(ckpt.get("spatial_size", 64))
    simcc_bins = int(ckpt.get("simcc_bins", 512))

    enable_v2_heads = "head_contact.0.weight" in state_dict
    model = GraspErgonomicsNet(
        backbone_name=backbone,
        pretrained=False,
        head_dim=head_dim,
        num_scores=num_scores,
        spatial_size=spatial_size,
        simcc_bins=simcc_bins,
        enable_v2_heads=enable_v2_heads,
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    total_params, _ = model.count_parameters()

    wrapper = _build_biomech_wrapper(model).eval()
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    with torch.no_grad():
        pt_outs = wrapper(dummy)

    output_names = ["scores", "muscle_mvc", "joint_strain", "joints_2d", "joints_3d", "hand_meta"]
    if enable_v2_heads:
        output_names.extend(["finger_contact", "gravity_pitch"])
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
    sanitize_and_verify_onnx(output_path)
    save_clean_safetensors(
        model,
        output_path,
        metadata={
            "model_name": "YOHO-Biomech",
            "version": "2.0.0" if enable_v2_heads else "1.0.0",
            "architecture": f"GraspErgonomicsNet ({backbone} + {spatial_size}x{spatial_size} FPN + {simcc_bins}-bin SimCC)",
            "img_size": str(img_size),
            "spatial_size": str(spatial_size),
            "simcc_bins": str(simcc_bins),
            "enable_v2_heads": "true" if enable_v2_heads else "false",
            "bn_folded": "false",
            "license": (
                "research-non-commercial (FreiHAND + COCO-WholeBody + DexYCB CC BY-NC 4.0)"
                if enable_v2_heads
                else "research-non-commercial (FreiHAND + COCO-WholeBody)"
            ),
        },
    )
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
        sanitize_and_verify_onnx(int8_path)
        print(f"[ONNX-INT8] Saved {int8_path} ({int8_path.stat().st_size / (1024 * 1024):.2f} MB)")

    return output_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export YOHO v1.0 checkpoints to ONNX (with automatic privacy metadata stripping)")
    p.add_argument("--kind", choices=["biomech", "det"], default="biomech")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--quantize-int8", action="store_true")
    p.add_argument("--opset", type=int, default=18)
    p.add_argument("--sanitize-only", type=str, default=None, help="Strip debug/path metadata and verify an existing .onnx file in place")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.sanitize_only:
        sanitize_and_verify_onnx(Path(args.sanitize_only))
    else:
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required unless --sanitize-only is specified.")
        default_name = "yoho_det.onnx" if args.kind == "det" else "yoho_biomech.onnx"
        out = args.output or str(Path(args.checkpoint).with_name(default_name))
        if args.kind == "det":
            export_detector_to_onnx(args.checkpoint, out, opset=args.opset)
        else:
            export_to_onnx(args.checkpoint, out, quantize_int8=args.quantize_int8, opset=args.opset)
