# Defect Vision

[中文 README](../README.md)

An end-to-end industrial surface inspection prototype: image acquisition and annotation, YOLO segmentation, CPU inference with ONNX Runtime, FastAPI, SQLite/PostgreSQL inspection records, and web/Windows review clients.

## Recorded real inference



Actual CPU model output on the existing 15-paper-image held-out test, not mock predictions. At confidence 0.25, all 6 defect images and 9 good images were correctly classified. Same-class bounding-box matching at IoU ≥ 0.50 found 11 of 12 annotated defects, with 2 extra predictions. The small, single-lighting paper simulation cannot establish industrial accuracy. [Detailed rerun (Chinese)](../reports/heldout_rerun_2026-12-31.md).

## Try it without model weights

1. [Download the repository ZIP](https://github.com/Zhu0081/defect-vision/archive/refs/heads/main.zip) and extract it.
2. Install Python 3.11 (recommended). On Windows, double-click `demo.bat`. The first run installs lightweight dependencies into its own environment.
3. In the browser, select a built-in synthetic sample, run inspection, view the saved result, and generate a template report.

On macOS/Linux:

```shell
python -m venv venv/demo
venv/demo/bin/python -m pip install -r requirements-demo.txt
venv/demo/bin/python scripts/quick_demo.py
```

**Mock mode is not trained-model inference.** The example images are synthetic; the mock detector produces reproducible artificial results from image content, not actual defect measurements. The application runs on loopback with a temporary SQLite database, separate from any real records; it does not call a hosted language model.

## Use your own compatible model and evaluate it

- [Windows portable build and download instructions](windows-release.md)
- [Custom YOLO ONNX compatibility and configuration](custom-model.md)
- [Dataset validation by workpiece, material and lighting](validation.md)

A separate domain test on 60 NEU-DET steel-scratch images produced no detections with the paper-mark model; the existing dedicated steel review model detected scratch images in 60/60 cases on that development set (105/121 boxes matched, no good images). This demonstrates why material-specific validation and models are necessary, not industrial production accuracy.

## Real inference and evidence

- [Model experiments and operational limits (Chinese)](../README.md#结果如实汇报)
- [Steel surface defect review](steel-station.md)
- [Steel model training and validation](steel-six.md)
- [API quick start](API_快速开始.md)
- [Source and tests](../tests)

The paper-mark simulation dataset's v4 model reported test segmentation mAP50 of 0.904 on a small held-out set of three workpieces; this is not a production-line acceptance rate. The steel review experiment used 360 development-validation images with no good-part examples and therefore cannot establish a real-world false-reject rate. Dataset and trained weights are not included. Prepare compatible weights according to the linked training instructions; check third-party licenses separately.

MIT license for repository code. This is a prototype, not a certified production inspection system.
