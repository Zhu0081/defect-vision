"""尺度敏感性探针：证明「把缺陷截图放大后反而检不出来」。

用法：
    python scripts/scale_probe.py                    # 用默认测试图
    python scripts/scale_probe.py --image 某张图.jpg
    python scripts/scale_probe.py --api http://127.0.0.1:8010

它会：找到纸张 → 按 100%/75%/55%/40%/28% 中心裁剪 → 每张都 POST /detect →
打印一张表，并做四组对照（放大回原尺寸 / 放大 1.5× / 模糊 / 贴回深色画布），
用来区分「尺度问题」和「模糊/分辨率问题」。

结论（2026-12-03 实测，card_p022_scratch_002.jpg，conf=0.25）：
    原图              4032x3024  ng 2 处 0.947
    仅纸张(去背景)     3335x2991  ng 3 处 0.936
    中心裁 75%        2500x2242  ng 3 处 0.852
    中心裁 55%        1834x1644  ok 0 处 0.000   ← 从这里开始全灭
    中心裁 40%        1334x1196  ok 0 处 0.000
    中心裁 28%         932x836   ok 0 处 0.000
    55% + 放大回 4032          ok 0 处 0.000
    55% + 放大 1.5×            ok 0 处 0.000
    55% + 高斯模糊             ok 0 处 0.000
    55% + 裁到纸角(带背景)      ok 0 处 0.000
    55% + 贴回深色画布         ng 3 处 0.348     ← 只有这个能救

原因：笔画在 1280 输入下原图约 6 px 宽，55% 裁剪后约 14 px —— 训练集里没有这么粗的线。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import urllib.request
import uuid

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = ROOT / "data" / "yolo" / "images" / "test" / "card_p022_scratch_002.jpg"


def detect(api: str, img: np.ndarray, conf: float, part: str, light: str) -> dict:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("编码失败")
    boundary = "----dv" + uuid.uuid4().hex
    chunks: list[bytes] = []
    for k, v in (("light", light), ("part_id", part), ("conf", str(conf))):
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
        )
    chunks.append(
        (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"probe.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n"
        ).encode()
    )
    chunks.append(buf.tobytes())
    chunks.append(f"\r\n--{boundary}--\r\n".encode())
    body = b"".join(chunks)
    req = urllib.request.Request(
        api.rstrip("/") + "/detect",
        body,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp)


def paper_box(img: np.ndarray) -> tuple[int, int, int, int]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 110, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        h, w = img.shape[:2]
        return 0, 0, w, h
    return cv2.boundingRect(max(cnts, key=cv2.contourArea))


def paste_on_canvas(crop: np.ndarray, size: tuple[int, int], dark: int = 40) -> np.ndarray:
    cw, ch = size
    canvas = np.full((ch, cw, 3), dark, np.uint8)
    hh, ww = crop.shape[:2]
    scale = min(cw / ww, ch / hh)
    resized = cv2.resize(crop, (int(ww * scale), int(hh * scale)), interpolation=cv2.INTER_AREA)
    ox, oy = (cw - resized.shape[1]) // 2, (ch - resized.shape[0]) // 2
    canvas[oy:oy + resized.shape[0], ox:ox + resized.shape[1]] = resized
    return canvas


def main() -> int:
    ap = argparse.ArgumentParser(description="尺度敏感性探针")
    ap.add_argument("--image", default=str(DEFAULT_IMAGE))
    ap.add_argument("--api", default="http://127.0.0.1:8010")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--part", default="p022")
    ap.add_argument("--light", default="side")
    args = ap.parse_args()

    src = pathlib.Path(args.image)
    img = cv2.imread(str(src))
    if img is None:
        print(f"读不到图片：{src}", file=sys.stderr)
        return 2

    H, W = img.shape[:2]
    x, y, w, h = paper_box(img)
    cx, cy = x + w // 2, y + h // 2
    print(f"原图 {W}x{H}   纸张框 x={x} y={y} w={w} h={h}（占画面 {w * h / (W * H) * 100:.1f}%）\n")

    def crop(frac: float, center: tuple[int, int] | None = None) -> np.ndarray:
        c = center or (cx, cy)
        hw, hh = int(w * frac / 2), int(h * frac / 2)
        return img[max(0, c[1] - hh):min(H, c[1] + hh), max(0, c[0] - hw):min(W, c[0] + hw)].copy()

    cases: list[tuple[str, np.ndarray]] = [("00 原图", img)]
    cases.append(("01 仅纸张(去背景)", img[y:y + h, x:x + w].copy()))
    for frac in (0.75, 0.55, 0.40, 0.28):
        cases.append((f"02 中心裁 {int(frac * 100)}%", crop(frac)))

    c55 = crop(0.55)
    cases.append(("03 55% 放大回原宽", cv2.resize(c55, (W, int(c55.shape[0] * W / c55.shape[1])),
                                                  interpolation=cv2.INTER_CUBIC)))
    cases.append(("04 55% 放大 1.5 倍", cv2.resize(c55, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)))
    cases.append(("05 55% + 高斯模糊", cv2.GaussianBlur(c55, (5, 5), 0)))
    cases.append(("06 55% 裁到纸角(带背景)", crop(0.55, center=(x + int(w * 0.18), y + int(h * 0.18)))))
    cases.append(("07 55% 贴回深色画布", paste_on_canvas(c55, (W, H))))

    print(f"{'用例':<26}{'尺寸':<14}{'判定':<6}{'缺陷数':<7}{'最高分':<8}")
    print("-" * 68)
    for tag, im in cases:
        try:
            r = detect(args.api, im, args.conf, args.part, args.light)
        except Exception as exc:  # noqa: BLE001 - 探针工具，直接打印
            print(f"{tag:<26}{'—':<14}请求失败：{exc}")
            continue
        items = r.get("defects") or r.get("items") or []
        top = max((i.get("score", 0.0) for i in items), default=0.0)
        hh, ww = im.shape[:2]
        print(f"{tag:<26}{f'{ww}x{hh}':<14}{r.get('verdict', '?'):<6}{len(items):<7}{top:<8.3f}")

    print("\n读法：如果只有『贴回深色画布』能检出，说明是尺度超出训练分布，而不是模糊或分辨率。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
