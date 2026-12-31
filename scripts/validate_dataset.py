"""Audit labeled data and evaluate real ONNX detection at a frozen threshold.

The manifest is local. No images, labels or predictions are sent to a server.
Run without arguments to use file pickers (e.g. PyCharm's Run button).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("image", "label", "workpiece", "split", "material", "light", "truth")
DEFAULT_CLASSES = ("scratch", "stain", "missing", "deform")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Box:
    label: str
    xyxy: tuple[float, float, float, float]

    def __post_init__(self):
        x1, y1, x2, y2 = self.xyxy
        if not (all(math.isfinite(v) and 0 <= v <= 1 for v in self.xyxy)
                and x1 < x2 and y1 < y2):
            raise ValueError(f"Invalid normalized bounding box: {self.xyxy}")


@dataclass(frozen=True)
class Sample:
    image: Path
    label: Path
    workpiece: str
    split: str
    material: str
    light: str
    truth: str
    gt: tuple[Box, ...]
    image_sha: str
    label_sha: str


def read_yolo(path: Path, classes: tuple[str, ...]) -> tuple[Box, ...]:
    """Accept YOLO xywh or segmentation polygons; derive bounding boxes."""
    boxes = []
    for n, row in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not row.strip():
            continue
        try:
            cid, *coords = row.split()
            index = int(cid)
            if not 0 <= index < len(classes):
                raise ValueError("unknown class id")
            v = tuple(map(float, coords))
            if not all(math.isfinite(x) and 0 <= x <= 1 for x in v):
                raise ValueError("coordinates outside [0,1]")
            if len(v) == 4:
                x, y, w, h = v
                # Permit small rounding error on normalized boundary.
                b = (x-w/2, y-h/2, x+w/2, y+h/2)
                if min(b) < -1e-6 or max(b) > 1+1e-6:
                    raise ValueError("bbox exceeds image")
                b = tuple(max(0., min(1., p)) for p in b)
            elif len(v) >= 6 and len(v) % 2 == 0:
                xs, ys = v[::2], v[1::2]
                b = (min(xs), min(ys), max(xs), max(ys))
            else:
                raise ValueError("expected four xywh values or polygon")
            boxes.append(Box(classes[index], b))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path}:{n}: {exc}") from exc
    return tuple(boxes)


def read_manifest(path: Path, classes=DEFAULT_CLASSES, split="test"):
    """Reject workpiece leakage, exact duplicate images, missing labels and GT inconsistencies."""
    if split not in ("val", "test"):
        raise ValueError("Only val/test may be evaluated")
    if not classes or len(set(classes)) != len(classes) or any(not c.strip() for c in classes):
        raise ValueError("Classes must be unique non-empty names in training order")
    samples, parts, hashes, files = [], {}, {}, set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not set(FIELDS) <= set(reader.fieldnames):
            raise ValueError("Manifest requires columns: " + ", ".join(FIELDS))
        for n, row in enumerate(reader, 2):
            values = {key: (row.get(key) or "").strip() for key in FIELDS}
            if not all(values.values()):
                raise ValueError(f"Manifest row {n}: all required fields must be filled")
            image, label = ((path.parent / values[key]).resolve() for key in ("image", "label"))
            wp, sp, material, light, truth = (values[key] for key in FIELDS[2:])
            if sp not in ("train", "val", "test"):
                raise ValueError(f"Row {n}: split must be train/val/test")
            if truth not in ("good", "defect"):
                raise ValueError(f"Row {n}: truth must be good/defect")
            if not image.is_file() or not label.is_file() or image == label:
                raise ValueError(f"Row {n}: missing/distinct image and explicit label file required")
            if image in files or label in files:
                raise ValueError(f"Row {n}: reused image/label path")
            if wp in parts and parts[wp] != (sp, material):
                raise ValueError(f"Row {n}: workpiece {wp} crosses splits or materials")
            image_sha = sha256(image)
            if image_sha in hashes:
                raise ValueError(f"Row {n}: identical image content also recorded at row {hashes[image_sha]}")
            gt = read_yolo(label, tuple(classes))
            if bool(gt) != (truth == "defect"):
                raise ValueError(f"Row {n}: truth disagrees with YOLO label; good requires an explicitly empty label")
            files.update((image, label))
            hashes[image_sha], parts[wp] = n, (sp, material)
            samples.append(Sample(image, label, wp, sp, material, light, truth, gt,
                                  image_sha, sha256(label)))
    if not any(x.split == "train" for x in samples):
        raise ValueError("Manifest must include actual training workpieces to check held-out leakage")
    if not any(x.split == split for x in samples):
        raise ValueError(f"No {split} samples")
    return samples


def box_iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a.xyxy
    bx1, by1, bx2, by2 = b.xyxy
    inter = max(0, min(ax2, bx2)-max(ax1, bx1)) * max(0, min(ay2, by2)-max(ay1, by1))
    union = (ax2-ax1)*(ay2-ay1)+(bx2-bx1)*(by2-by1)-inter
    return inter/union


def match_instances(gt, pred, iou=0.5):
    """Maximum-cardinality one-to-one same-class box matches at a fixed IoU.

    Unlike a simple 'any overlapping box' test, duplicate predictions cannot match
    the same defect. Augmenting paths avoid order-dependent artificial FN/FP.
    This is a fixed-threshold box metric, not COCO mAP or mask-IoU.
    """
    if not 0 < iou <= 1:
        raise ValueError("IoU must be in (0, 1]")
    edges = [[j for j, p in enumerate(pred) if g.label == p.label and box_iou(g, p) >= iou]
             for g in gt]
    owner = {}

    def visit(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or visit(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(gt)):
        visit(i, set())
    return sorted((i, j) for j, i in owner.items())


def rate(num, den):
    return num / den if den else None


def totals(rows):
    tp = sum(r["image_tp"] for r in rows)
    fp = sum(r["image_fp"] for r in rows)
    fn = sum(r["image_fn"] for r in rows)
    tn = sum(r["image_tn"] for r in rows)
    object_tp = sum(r["object_tp"] for r in rows)
    object_fp = sum(r["object_fp"] for r in rows)
    object_fn = sum(r["object_fn"] for r in rows)
    parts = defaultdict(list)
    for r in rows:
        parts[r["workpiece"]].append(r)
    part_tp = part_fp = part_fn = part_tn = 0
    for frames in parts.values():
        gt = any(r["n_gt"] for r in frames)
        pred = any(r["n_pred"] for r in frames)
        part_tp += int(gt and pred)
        part_fp += int(not gt and pred)
        part_fn += int(gt and not pred)
        part_tn += int(not gt and not pred)
    return dict(images=len(rows), workpieces=len(parts), good_images=tn+fp, defect_images=tp+fn,
                image_tp=tp, image_fp=fp, image_fn=fn, image_tn=tn,
                image_miss_rate=rate(fn, fn+tp), image_false_reject_rate=rate(fp, fp+tn),
                part_tp=part_tp, part_fp=part_fp, part_fn=part_fn, part_tn=part_tn,
                part_miss_rate=rate(part_fn, part_fn+part_tp),
                part_false_reject_rate=rate(part_fp, part_fp+part_tn),
                object_tp=object_tp, object_fp=object_fp, object_fn=object_fn,
                labeled_objects=object_tp+object_fn, predicted_objects=object_tp+object_fp,
                object_miss_rate=rate(object_fn, object_tp+object_fn),
                object_precision=rate(object_tp, object_tp+object_fp))


def evaluate(samples, detector, split="test", conf=0.25, iou=0.5, decode=None, classes=DEFAULT_CLASSES):
    """Run the exact supplied deploy detector with a fixed threshold; abort on invalid data."""
    if not 0 < conf <= 1 or not 0 < iou <= 1:
        raise ValueError("Confidence and IoU must be in (0, 1]")
    if getattr(detector, "is_mock", True):
        raise ValueError("Mock/unknown detector is not valid evidence")
    if decode is None:
        import cv2
        import numpy as np
        decode = lambda p: cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    rows = []
    per_class = defaultdict(lambda: dict(tp=0, fp=0, fn=0))
    for s in samples:
        if s.split != split:
            continue
        img = decode(s.image)
        if img is None:
            raise ValueError(f"Cannot decode {s.image}; entire evaluation aborted")
        result = []
        for d in detector.predict(img, conf):
            if not math.isfinite(d.score) or not 0 <= d.score <= 1:
                raise ValueError(f"Invalid confidence on {s.image}")
            if d.label not in classes:
                raise ValueError(f"Unknown prediction label {d.label!r}; class mapping may be wrong")
            if d.score >= conf:
                result.append(Box(d.label, tuple(d.box)))
        matched = match_instances(s.gt, result, iou)
        gt_m = {i for i, j in matched}
        pred_m = {j for i, j in matched}
        for i, g in enumerate(s.gt):
            per_class[g.label]["tp" if i in gt_m else "fn"] += 1
        for j, p in enumerate(result):
            if j not in pred_m:
                per_class[p.label]["fp"] += 1
        n_gt, n_pred, hits = len(s.gt), len(result), len(matched)
        rows.append(dict(image=s.image.name, image_sha=s.image_sha, workpiece=s.workpiece,
                         material=s.material, light=s.light, n_gt=n_gt, n_pred=n_pred,
                         image_tp=int(bool(n_gt and n_pred)), image_fn=int(bool(n_gt and not n_pred)),
                         image_fp=int(bool(not n_gt and n_pred)), image_tn=int(not n_gt and not n_pred),
                         object_tp=hits, object_fn=n_gt-hits, object_fp=n_pred-hits))
    if not rows:
        raise ValueError("No images evaluated")
    by_group = {}
    for dims in (("material",), ("light",), ("material", "light")):
        groups = defaultdict(list)
        for r in rows:
            groups[tuple(r[k] for k in dims)].append(r)
        by_group["+".join(dims)] = [
            dict(zip(dims, key), metrics=totals(group)) for key, group in sorted(groups.items())]
    return rows, {"overall": totals(rows), "strata": by_group,
                  "per_class": {c: dict(per_class[c], labeled=per_class[c]["tp"]+per_class[c]["fn"],
                                        predicted=per_class[c]["tp"]+per_class[c]["fp"])
                                for c in classes}}


def write_report(output, rows, metrics, provenance):
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps({"provenance": provenance, **metrics},
                                                    ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "images.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    m = metrics["overall"]
    def fmt(value):
        return "N/A (分母为零)" if value is None else f"{value:.1%}"
    def line(name, x):
        return (f"|{name}|{x['workpieces']}|{x['images']}|{x['defect_images']}|{x['good_images']}|"
                f"{x['image_fn']}/{x['defect_images']} ({fmt(x['image_miss_rate'])})|"
                f"{x['image_fp']}/{x['good_images']} ({fmt(x['image_false_reject_rate'])})|"
                f"{x['object_fn']}/{x['labeled_objects']} ({fmt(x['object_miss_rate'])})|"
                f"{x['object_fp']}/{x['predicted_objects']}|")
    lines = ["# 固定阈值验证（本地数据）", "",
             f"模型 SHA256: `{provenance['model_sha256']}`",
             f"划分: {provenance['split']}；置信度: {provenance['confidence']}；框 IoU: {provenance['iou']}", "",
             "同类一对一框匹配，不是 mask IoU 或 mAP。重复视角仍是不同图像，同工件不等于独立样本。",
             "本工具只能核查提供的清单，无法证明未列出的训练/调参样本不存在。", "",
             "|范围|工件数|图片数|缺陷图|良品图|图像漏检|图像过杀|缺陷级漏检|未匹配预测/预测数|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|", line("总体", m)]
    def safe(v):
        return str(v).replace("|", "\\|").replace("\n", " ").replace("\r", " ")
    for dim, strata in metrics["strata"].items():
        for g in strata:
            lines.append(line(" / ".join(safe(g[k]) for k in dim.split("+")), g["metrics"]))
    lines.extend(["", "工件级按该工件所列图片任意一次 NG 聚合，仅为本次拍摄协议的结果。",
                  "没有良品图/缺陷实例的分组相应比率为 N/A，不可写成 0%。",
                  "测试集不可回头调阈值；如根据结果调整，必须另留独立工件重测。",
                  "详细 TP、FP、FN、TN 和逐类分母见 report.json，逐图核对见 images.csv。", ""])
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def run(args):
    classes = tuple(c.strip() for c in args.classes.split(","))
    samples = read_manifest(args.manifest, classes, args.split)
    split_counts = {sp: dict(images=sum(s.split == sp for s in samples),
                             workpieces=len({s.workpiece for s in samples if s.split == sp}))
                    for sp in ("train", "val", "test")}
    print("Manifest audit passed:", split_counts)
    if args.audit_only:
        return
    if not args.model or not args.model.is_file():
        raise ValueError("A real trusted local ONNX model is required; no mock fallback")
    if not args.output:
        raise ValueError("Choose a new output folder")
    sys.path.insert(0, str(ROOT))
    from src.service.detector import OnnxDetector
    detector = OnnxDetector(args.model, conf=args.conf, imgsz=args.imgsz, labels=classes)
    rows, metrics = evaluate(samples, detector, args.split, args.conf, args.iou, classes=classes)
    provenance = dict(model_sha256=sha256(args.model), manifest_sha256=sha256(args.manifest),
                      split_counts=split_counts, split=args.split, confidence=args.conf,
                      iou=args.iou, imgsz=args.imgsz, classes=list(classes),
                      evaluated_at=datetime.now(timezone.utc).isoformat(), mock=False,
                      sample_hashes=[dict(image=s.image_sha, label=s.label_sha, split=s.split, workpiece=s.workpiece)
                                     for s in samples])
    write_report(args.output, rows, metrics, provenance)
    print("Saved:", args.output)


def gui():
    from tkinter import Tk, filedialog, simpledialog, messagebox
    root = Tk()
    root.withdraw()
    try:
        manifest = filedialog.askopenfilename(title="选择验证清单 CSV", filetypes=[("CSV", "*.csv")])
        if not manifest:
            return
        model = filedialog.askopenfilename(title="选择可信的本地 ONNX 模型", filetypes=[("ONNX", "*.onnx")])
        if not model:
            return
        classes = simpledialog.askstring("类别映射", "填写训练时的类别顺序（英文逗号分隔）",
                                         initialvalue=",".join(DEFAULT_CLASSES))
        size = simpledialog.askinteger("输入尺寸", "与模型导出时一致", initialvalue=1280, minvalue=32)
        conf = simpledialog.askfloat("锁定置信度", "在验证集确定阈值，不可用测试集调参",
                                     initialvalue=.25, minvalue=.000001, maxvalue=1.)
        split = simpledialog.askstring("评估划分", "val（选阈值）或 test（最终评估）", initialvalue="test")
        parent = filedialog.askdirectory(title="选择报告保存位置")
        if None in (classes, size, conf, split) or not parent:
            return
        out = Path(parent) / datetime.now().strftime("validation_%Y%m%d_%H%M%S")
        run(argparse.Namespace(manifest=Path(manifest), model=Path(model), classes=classes,
                               imgsz=size, conf=conf, iou=.5, split=split, output=out, audit_only=False))
        messagebox.showinfo("验证完成", f"报告已保存至：\n{out}")
    except Exception as exc:
        messagebox.showerror("验证失败（没有生成有效结果）", str(exc))
    finally:
        root.destroy()


def main():
    if len(sys.argv) == 1:
        gui()
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--classes", default=",".join(DEFAULT_CLASSES))
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--conf", type=float, default=.25)
    p.add_argument("--iou", type=float, default=.5)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--audit-only", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
