"""Synthetic ONNX contracts only: these constant graphs are not trained models."""

import cv2
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from src.service.detector import OnnxDetector, ModelContractError, LABELS, build_detector


def make_model(path, pred, *, proto=None, names=None, input_shape=None, metadata=None):
    shape = input_shape or [1, 3, 64, 64]
    arrays = [("output0", np.asarray(pred, dtype=np.float32))]
    if proto is not None:
        arrays.append(("output1", np.asarray(proto, dtype=np.float32)))
    graph = helper.make_graph(
        [
            helper.make_node("Constant", [], [name], value=numpy_helper.from_array(array))
            for name, array in arrays
        ], "SYNTHETIC_contract_only",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, shape)],
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, list(array.shape))
            for name, array in arrays
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    values = dict(metadata or {})
    if names is not None:
        values["names"] = str(names)
    helper.set_model_props(model, values)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("DV_CLASS_NAMES", "DV_IMGSZ", "DV_REQUIRE_MODEL_LABELS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DV_THREADS", "1")


def boxes(scores):
    return np.array([32, 32, 32, 32, *scores], dtype=np.float32).reshape(1, -1, 1)


def test_metadata_names_order_fixed_input_and_prediction(tmp_path):
    path = make_model(tmp_path / "缺陷.onnx", boxes([.1, .91]),
                      names={1: "气泡", 0: "裂纹"}, metadata={"task": "detect"})
    detector = OnnxDetector(path)
    assert detector.labels == ("裂纹", "气泡")
    assert detector.imgsz == 64
    assert detector.model_type == "detect"
    assert not detector.is_mock
    import hashlib
    assert detector.model_sha == hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    result = detector.predict(np.zeros((64, 64, 3), dtype=np.uint8))
    assert len(result) == 1
    assert result[0].label == "气泡"
    assert result[0].score == .91
    assert result[0].box == (.25, .25, .75, .75)
    assert not detector.predict(np.zeros((64, 64, 3), dtype=np.uint8), conf=.95)


def test_custom_labels_mask_segments_and_explicit_mapping(tmp_path):
    path = make_model(tmp_path / "seg.onnx",
                      np.array([32, 32, 32, 32, .92, 10, 0]).reshape(1, 7, 1),
                      proto=np.ones((1, 2, 16, 16), dtype=np.float32),
                      names={0: "original"}, metadata={"task": "segment"})
    detector = OnnxDetector(path, labels=["裂纹"])
    result = detector.predict(np.zeros((64, 64, 3), dtype=np.uint8))
    assert detector.model_type == "segment"
    assert len(result) == 1 and result[0].label == "裂纹"
    assert len(result[0].polygon) >= 3
    assert result[0].polygons[0] == result[0].polygon


def test_legacy_four_classes_remain_when_no_metadata(tmp_path):
    path = make_model(tmp_path / "legacy.onnx", boxes([.8, .0, .0, .0]))
    assert OnnxDetector(path).labels == tuple(LABELS)


def test_strict_custom_requires_names_and_accepts_environment_override(tmp_path, monkeypatch):
    path = make_model(tmp_path / "custom.onnx", boxes([.8, .1]))
    monkeypatch.setenv("DV_REQUIRE_MODEL_LABELS", "1")
    with pytest.raises(ModelContractError, match="names"):
        OnnxDetector(path)
    monkeypatch.setenv("DV_CLASS_NAMES", "裂纹, 气泡")
    assert OnnxDetector(path).labels == ("裂纹", "气泡")


def test_dynamic_custom_input_requires_size(tmp_path, monkeypatch):
    path = make_model(tmp_path / "dynamic.onnx", boxes([.8]), names=["chip"],
                      input_shape=[1, 3, "height", "width"])
    monkeypatch.setenv("DV_REQUIRE_MODEL_LABELS", "1")
    with pytest.raises(ModelContractError, match="DV_IMGSZ"):
        OnnxDetector(path)
    assert OnnxDetector(path, imgsz=64).imgsz == 64


@pytest.mark.parametrize("case,match", [
    ("wrong-class-count", "输出通道数"),
    ("bad-label", "类别名"),
    ("non-square", "正方形"),
    ("nms", "NMS"),
    ("wrong-layout", "输出通道数"),
    ("bad-score", "分数"),
    ("nan", "NaN"),
    ("not-detect", "仅支持"),
])
def test_incompatible_contract_is_rejected_at_start(tmp_path, case, match):
    kwargs = {"names": ["chip"]}
    pred = boxes([.8])
    if case == "wrong-class-count":
        kwargs["names"] = ["chip", "crack"]
    elif case == "bad-label":
        kwargs["names"] = ["<script>"]
    elif case == "non-square":
        kwargs["input_shape"] = [1, 3, 64, 96]
    elif case == "nms":
        kwargs["metadata"] = {"args": "{'nms': True}"}
    elif case == "wrong-layout":
        pred = pred.transpose(0, 2, 1)
    elif case == "bad-score":
        pred[0, 4, 0] = 1.5
    elif case == "nan":
        pred[0, 4, 0] = np.nan
    elif case == "not-detect":
        kwargs["metadata"] = {"task": "classify"}
    path = make_model(tmp_path / "bad.onnx", pred, **kwargs)
    with pytest.raises(ModelContractError, match=match):
        OnnxDetector(path)


def test_fixed_input_override_mismatch_and_fail_closed(tmp_path, monkeypatch):
    from src.service import config
    path = make_model(tmp_path / "fixed.onnx", boxes([.8]), names=["chip"])
    with pytest.raises(ModelContractError, match="输入高度"):
        OnnxDetector(path, imgsz=96)
    monkeypatch.setattr(config, "ALLOW_MOCK", False)
    with pytest.raises(RuntimeError, match="不允许静默降级"):
        build_detector(path, imgsz=96)
    assert not build_detector(path, imgsz=64).is_mock


def test_custom_model_through_api_history_and_inference_failure(tmp_path, monkeypatch, client):
    from src.service.main import app
    from src.service import config
    path = make_model(tmp_path / "custom.onnx", boxes([.8]), names=["裂纹"])
    detector = OnnxDetector(path)
    monkeypatch.setitem(app.state._state, "detector", detector)
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "质检记录")
    health = client.get("/health").json()
    assert health["class_names"] == ["裂纹"]
    assert health["imgsz"] == 64
    assert health["model_type"] == "detect"
    assert health["model_sha"] == detector.model_sha
    assert health["is_mock"] is False
    ok, buf = cv2.imencode(".png", np.zeros((64, 64, 3), dtype=np.uint8))
    assert ok
    response = client.post("/detect", files={"file": ("synthetic.png", buf.tobytes(), "image/png")})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["is_mock"] is False and result["items"][0]["label"] == "裂纹"
    assert result["verdict"] == "ng"
    historical = client.get(f"/records/{result['inspection_id']}").json()
    assert historical["items"][0]["label"] == "裂纹"
    assert client.get(result["image_url"]).status_code == 200
    before = len(list(config.UPLOAD_DIR.rglob("*.jpg")))
    def fail(*args, **kwargs):
        raise ModelContractError("invalid output")
    monkeypatch.setattr(detector, "predict", fail)
    invalid = client.post("/detect", files={"file": ("bad.png", buf.tobytes(), "image/png")})
    assert invalid.status_code == 503
    assert "verdict" not in invalid.json()
    assert len(list(config.UPLOAD_DIR.rglob("*.jpg"))) == before
