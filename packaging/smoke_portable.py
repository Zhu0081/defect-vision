"""Launch the packaged executable and test the public HTTP entry points.

The real-runtime case uses a generated constant-output ONNX fixture. It checks
packaging, loading and decoding only, never the accuracy of a trained model.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import httpx


def sample_png(size: int = 64) -> bytes:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (struct.pack("!I", len(payload)) + kind + payload
                + struct.pack("!I", zlib.crc32(kind + payload)))
    pixels = (b"\0" + bytes([160, 160, 160]) * size) * size
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack("!2I5B", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(pixels))
            + chunk(b"IEND", b""))


def make_fixture(path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])
    out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 5, 1])
    # Raw YOLO detection output: xywh in input pixels, then one class score.
    tensor = helper.make_tensor("fixture", TensorProto.FLOAT, [1, 5, 1],
                                [32.0, 32.0, 24.0, 16.0, 0.9])
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["output0"], value=tensor)],
        "constant-output-smoke", [inp], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def exercise(executable: list[str], *, real: bool = False) -> None:
    with tempfile.TemporaryDirectory(prefix="dv-pack-smoke-") as directory:
        root = Path(directory)
        ready, stop = root / "ready.json", root / "stop"
        args = executable + ["--headless", "--ready-file", str(ready), "--stop-file", str(stop)]
        if real:
            fixture = root / "constant-smoke.onnx"
            make_fixture(fixture)
            args += ["--model", str(fixture), "--classes", "synthetic"]
        env = os.environ.copy()
        env["LOCALAPPDATA"] = str(root / "profile")
        # Try inherited production settings to prove the launcher overrides them.
        env["DV_MODEL_PATH"] = str(root / "wrong.onnx")
        env["DV_DATABASE_URL"] = "postgresql://invalid/should_not_connect"
        env["DV_API_TOKEN"] = "should_not_be_required"
        env["DV_LLM_API_KEY"] = "should_not_be_used"
        env["DV_CLASS_NAMES"] = "wrong,inherited,class"
        env["DV_IMGSZ"] = "42"
        env["DV_REQUIRE_MODEL_LABELS"] = "1"
        process = subprocess.Popen(args, env=env, cwd=root)
        info = None
        try:
            timeout = time.monotonic() + 90
            while not ready.exists():
                if process.poll() is not None:
                    raise RuntimeError(f"launcher exited early with {process.returncode}")
                if time.monotonic() > timeout:
                    raise TimeoutError("launcher did not become ready")
                time.sleep(0.1)
            info = json.loads(ready.read_text(encoding="utf-8"))
            assert info["url"].startswith("http://127.0.0.1:")
            with httpx.Client(base_url=info["url"], timeout=10, trust_env=False) as client:
                health = client.get("/health")
                health.raise_for_status()
                assert health.json()["is_mock"] is (not real), health.text
                assert health.json()["db"] == "sqlite"
                index = client.get("/")
                index.raise_for_status()
                assert "模拟体验" in index.text
                assert client.get("/static/steel.html").status_code == 200
                result = client.post("/detect", files={"file": ("sample.png", sample_png(), "image/png")})
                result.raise_for_status()
                data = result.json()
                assert data["is_mock"] is (not real), data
                if real:
                    assert data["n_defects"] == 1 and data["items"][0]["label"] == "synthetic", data
                iid = data["inspection_id"]
                assert client.get(f"/records/{iid}").json()["is_mock"] is (not real)
                assert client.get(f"/image/{iid}").status_code == 200
                report = client.post(f"/records/{iid}/report")
                report.raise_for_status()
                assert report.json()["source"] == "template"
                if not real:
                    assert "Mock" in report.json()["text"]
        except Exception:
            for log in (root / "profile" / "DefectVision").glob("*.log"):
                print(f"--- {log.name} ---\n{log.read_text(encoding='utf-8', errors='replace')}")
            raise
        finally:
            stop.touch()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
        assert process.returncode == 0, process.returncode
        assert info
        assert Path(info["data_dir"]).exists() is real
        print("PASS: " + ("packaged ONNX fixture" if real else "isolated mock demo"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--demo-only", action="store_true")
    args = parser.parse_args()
    path = args.executable.resolve()
    command = [sys.executable, str(path)] if path.suffix == ".py" else [str(path)]
    exercise(command)
    if not args.demo_only:
        exercise(command, real=True)


if __name__ == "__main__":
    main()
