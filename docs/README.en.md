# Defect Vision

[中文 README](../README.md)

An end-to-end industrial surface inspection prototype: image acquisition and annotation, YOLO segmentation, CPU inference with ONNX Runtime, FastAPI, SQLite/PostgreSQL inspection records, and web/Windows review clients.

## Real hot-rolled steel defect review

Six defect types: crazing, inclusion, patches, pitted surfaces, rolled-in scale and scratches. Uses the NEU-DET benchmark; the existing dedicated review model was evaluated on 360 development-validation images (345 matching predicted label sets; no good-part examples). This is not independent field accuracy.

[Original NEU dataset and sample images](https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm) · [Steel station](steel-station.md) · [Training and validation](steel-six.md) · [Per-image results](../reports/steel_six_v2.csv). Dataset authors: Kechen Song and Yunhui Yan et al., Northeastern University. Third-party sample images and model weights are not redistributed here.

## Try it without model weights

1. From the current repository branch select **Code → Download ZIP**, then extract it.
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

### Paper-mark simulation: actual ONNX rerun

Actual CPU model output on the existing 15-paper-image held-out test, not mock predictions. At confidence 0.25, all 6 defect images and 9 good images were correctly classified. Same-class bounding-box matching at IoU ≥ 0.50 found 11 of 12 annotated defects, with 2 extra predictions. The small, single-lighting paper simulation cannot establish industrial accuracy. [Detailed rerun (Chinese)](../reports/heldout_rerun_2026-12-31.md).

- [Model experiments and operational limits (Chinese)](../README.md#结果如实汇报)
- [Steel surface defect review](steel-station.md)
- [Steel model training and validation](steel-six.md)
- [API quick start](API_快速开始.md)
- [Source and tests](../tests)

The paper-mark simulation dataset's v4 model reported test segmentation mAP50 of 0.904 on a small held-out set of three workpieces; this is not a production-line acceptance rate. The steel review experiment used 360 development-validation images with no good-part examples and therefore cannot establish a real-world false-reject rate. Dataset and trained weights are not included. Prepare compatible weights according to the linked training instructions; check third-party licenses separately.

MIT license for repository code. This is a prototype, not a certified production inspection system.
