"""Security, integrity, privacy, and static web-demo regression tests for YOHO."""

from __future__ import annotations

import hashlib
import re
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def test_web_demo_sri_csp_and_dom_integrity() -> None:
    html = (PROJECT_ROOT / "web_demo" / "index.html").read_text(encoding="utf-8")
    js = (PROJECT_ROOT / "web_demo" / "app.js").read_text(encoding="utf-8")
    space_readme = (PROJECT_ROOT / "web_demo" / "README.md").read_text(encoding="utf-8")

    # 1. Every external https:// <script> tag must enforce SRI + crossorigin + referrerpolicy
    ext_scripts = re.findall(r"<script\b[^>]*\bsrc=\"https://[^\"]+\"[^>]*>", html, flags=re.I | re.S)
    assert len(ext_scripts) >= 1, "Expected pinned onnxruntime-web external script tag"
    for tag in ext_scripts:
        assert re.search(r'\bintegrity="sha384-[A-Za-z0-9+/=]{60,}"', tag), f"Missing SHA-384 SRI on {tag}"
        assert 'crossorigin="anonymous"' in tag, f"Missing crossorigin='anonymous' on {tag}"
        assert 'referrerpolicy="no-referrer"' in tag, f"Missing referrerpolicy='no-referrer' on {tag}"

    # 2. Strict document-level CSP & Referrer Policy
    assert '<meta name="referrer" content="strict-origin-when-cross-origin"' in html
    csp_match = re.search(
        r'<meta\s+http-equiv="Content-Security-Policy"\s+content="([^"]+)"',
        html,
        flags=re.I | re.S,
    )
    assert csp_match is not None, "Missing Content-Security-Policy meta tag"
    csp = csp_match.group(1)
    for required in (
        "default-src 'self'",
        "'wasm-unsafe-eval'",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'self'",
        "media-src 'self' blob:",
        "https://cdn.jsdelivr.net/npm/onnxruntime-web@",
    ):
        assert required in csp, f"CSP missing required token: {required}"
    assert "'unsafe-eval'" not in csp.replace("'wasm-unsafe-eval'", ""), "Disallowed 'unsafe-eval' in CSP"
    assert "upgrade-insecure-requests" not in csp, "Do not break local http://localhost static serving"

    # 3. Every JS getElementById reference must exist in index.html
    html_ids = set(re.findall(r'\bid="([^"]+)"', html))
    js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', js))
    missing = sorted(js_ids - html_ids)
    assert not missing, f"DOM IDs referenced by app.js missing from index.html: {missing}"

    # 4. HF Space short_description length <= 60 chars
    sd_match = re.search(r"^short_description:\s*(.+)$", space_readme, flags=re.M)
    assert sd_match is not None
    assert len(sd_match.group(1).strip()) <= 60


def test_onnx_privacy_stripper_and_assertion() -> None:
    import onnx
    from onnx import TensorProto, helper

    from src.export_onnx import assert_no_local_paths_in_onnx, sanitize_and_verify_onnx

    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = Path(tmpdir) / "leaky_test.onnx"
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
        node = helper.make_node("Relu", inputs=["x"], outputs=["y"], name="relu_0")
        prop = node.metadata_props.add()
        prop.key = "pkg.torch.onnx.stack_trace"
        prop.value = 'File "/home/secretuser/.venvs/private-env/lib/python3.12/site-packages/demo.py", line 1'
        graph = helper.make_graph([node], "test_graph", [x], [y])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        onnx.save_model(model, str(onnx_path))

        # Must abort on leaky ONNX and redact username in error message
        raised = False
        try:
            assert_no_local_paths_in_onnx(onnx_path)
        except RuntimeError as exc:
            raised = True
            assert "secretuser" not in str(exc), "Raw username must be redacted in error output"
            assert "/home/<REDACTED>" in str(exc)
        assert raised, "assert_no_local_paths_in_onnx must fail on leaky metadata"

        # Sanitizer must strip the metadata and pass clean verification
        removed = sanitize_and_verify_onnx(onnx_path)
        assert removed == 1
        assert_no_local_paths_in_onnx(onnx_path)


def test_app_weight_sha256_verification() -> None:
    from src.app import EXPECTED_WEIGHT_SHA256, compute_file_sha256, verify_weight_sha256

    for fname in ("yoho_det.onnx", "yoho_biomech.onnx", "yoho_det.safetensors", "yoho_biomech.safetensors"):
        digest = EXPECTED_WEIGHT_SHA256.get(fname, "")
        assert re.fullmatch(r"[0-9a-f]{64}", digest), f"Invalid SHA-256 entry for {fname}"

    with tempfile.TemporaryDirectory() as tmpdir:
        sample = Path(tmpdir) / "yoho_det.onnx"
        payload = b"yoho-integrity-test-bytes"
        sample.write_bytes(payload)
        good_digest = hashlib.sha256(payload).hexdigest()
        assert compute_file_sha256(sample) == good_digest
        assert verify_weight_sha256(sample, expected_sha256=good_digest) == good_digest

        tampered = False
        try:
            verify_weight_sha256(sample)  # compares against official yoho_det.onnx SHA-256
        except ValueError:
            tampered = True
        assert tampered, "Tampered official weight file must raise ValueError"

    # Inference and export code paths must never use unsafe pickle deserialization
    for rel in ("src/app.py", "src/export_onnx.py"):
        src_txt = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert "weights_only=False" not in src_txt, f"Unsafe torch.load(weights_only=False) found in {rel}"


def test_repo_privacy_and_english_purity() -> None:
    skip_dirs = {".git", ".venv", "venv", "__pycache__", "data", "outputs", "models", "node_modules"}
    text_exts = {".py", ".js", ".html", ".css", ".md", ".json", ".sh", ".yml", ".yaml", ".txt", ".ipynb"}
    secret_pat = re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,})")
    host_path_pat = re.compile(r"(?:/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\)")
    cjk_pat = re.compile(r"[\u4e00-\u9fff]")

    for p in sorted(PROJECT_ROOT.rglob("*")):
        if any(part in skip_dirs for part in p.parts) or not p.is_file():
            continue
        if p.suffix.lower() not in text_exts:
            continue
        rel = p.relative_to(PROJECT_ROOT).as_posix()
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert not secret_pat.search(txt), f"Potential secret found in {rel}"
        if rel not in ("src/export_onnx.py", "colab_train_and_demo.ipynb", "tests/test_security_and_web.py"):
            assert not host_path_pat.search(txt), f"Local host path found in {rel}"
        if rel != "README_ZH.md":
            for lineno, line in enumerate(txt.splitlines(), 1):
                if rel == "README.md" and "[\u7b80\u4f53\u4e2d\u6587](README_ZH.md)" in line:
                    continue
                assert not cjk_pat.search(line), f"Unexpected CJK character in {rel}:{lineno}"


if __name__ == "__main__":
    test_web_demo_sri_csp_and_dom_integrity()
    test_onnx_privacy_stripper_and_assertion()
    test_app_weight_sha256_verification()
    test_repo_privacy_and_english_purity()
    print("[PASS] Security, SRI/CSP, ONNX privacy, SHA-256 & repo hygiene tests passed!")
