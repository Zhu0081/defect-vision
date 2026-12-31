from pathlib import Path

from scripts.quick_demo import demo_environment


def test_demo_isolated_from_production(tmp_path):
    env = demo_environment(tmp_path)
    assert env["DV_DATABASE_URL"] == f"sqlite:///{(tmp_path / 'demo.db').as_posix()}"
    assert Path(env["DV_UPLOAD_DIR"]).parent == tmp_path
    assert not Path(env["DV_MODEL_PATH"]).exists()
    assert env["DV_ALLOW_MOCK"] == "1"
    assert env["DV_LLM_API_KEY"] == ""
    assert env["DV_API_TOKEN"] == ""


def test_demo_sample_controls_present(client):
    health = client.get("/health").json()
    assert health["is_mock"]
    page = client.get("/").text
    assert 'id="demo-samples"' in page
    assert 'id="sample-a"' in page and 'id="sample-b"' in page
    assert "模拟体验" in page


def test_mock_report_cannot_be_a_quality_decision(client, monkeypatch):
    import cv2
    import numpy as np
    from src.service import config, llm

    monkeypatch.setattr(config, "LLM_API_KEY", "test-key")

    calls = []

    async def fail_if_called(*args, **kwargs):
        calls.append(True)
        raise AssertionError("Mock must not call an external model")

    monkeypatch.setattr(llm, "_call_llm", fail_if_called)
    _, image = cv2.imencode(".png", np.full((48, 48, 3), 128, np.uint8))
    response = client.post("/detect", files={"file": ("sample.png", image.tobytes(), "image/png")})
    response.raise_for_status()
    iid = response.json()["inspection_id"]
    report = client.post(f"/records/{iid}/report").json()
    assert not calls
    assert report["source"] == "template"
    assert "Mock 模拟报告（非真实检测）" in report["text"]
    assert "不得依据此报告放行或判废" in report["text"]
    assert client.post(f"/records/{iid}/report").json()["cached"]
