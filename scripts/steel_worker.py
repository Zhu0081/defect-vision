"""Local WinForms worker. One request per frame, no network listener."""
import base64
import json
import socket
import struct
import sys
import time

import cv2
import numpy as np

from src.service.steel import screen


def read_exact(sock, size):
    data = bytearray()
    while len(data) < size:
        block = sock.recv(size - len(data))
        if not block:
            raise ConnectionError("PLC 连接中断")
        data.extend(block)
    return bytes(data)


def read_register(host, port, unit, address):
    request = struct.pack(">HHHBBHH", 1, 0, 6, unit, 3, address, 1)
    with socket.create_connection((host, port), timeout=1.5) as sock:
        sock.sendall(request)
        seq, proto, length, device, code = struct.unpack(">HHHBB", read_exact(sock, 8))
        if (seq, proto, device) != (1, 0, unit):
            raise ValueError("PLC 响应标识不匹配")
        if code == 131 and length == 3:
            raise ValueError(f"PLC 异常码 {read_exact(sock, 1)[0]}")
        if length != 5 or code != 3:
            raise ValueError("PLC 功能码或长度错误")
        count, value = struct.unpack(">BH", read_exact(sock, 3))
        if count != 2:
            raise ValueError("PLC 数据长度错误")
        return value


class Station:
    def __init__(self):
        self.capture = None
        self.source = None
        self.previous = None

    def close(self):
        if self.capture is not None:
            self.capture.release()
        self.capture = None
        self.source = None
        self.previous = None

    def acquire(self, kind, path):
        if kind == "image":
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError("无法解码图片")
            return img
        if self.capture is None:
            self.capture = cv2.VideoCapture(int(path) if kind == "camera" else path)
            if not self.capture.isOpened():
                self.close()
                raise OSError("无法打开相机或视频")
        ok, frame = self.capture.read()
        if not ok:
            self.close()
            if kind == "video":
                return None
            raise OSError("相机丢帧，请检查连接")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        side = min(w, h)
        x, y = (w-side)//2, (h-side)//2
        return gray[y:y+side, x:x+side]

    def step(self, job):
        kind, path, plc = job["kind"], job["path"], job.get("plc")
        source = (kind, path, plc)
        if self.source != source:
            self.close()
            self.source = source
        if plc:
            if kind != "camera":
                raise ValueError("PLC 触发仅支持相机")
            value = read_register(*plc)
            rising = self.previous == 0 and value == 1
            self.previous = value
            if not rising:
                return {"waiting": value}
            # Reopen on trigger to avoid a buffered frame from the previous part.
            if self.capture is not None:
                self.capture.release()
                self.capture = None
        gray = self.acquire(kind, path)
        if gray is None:
            return {"eof": True}
        start = time.perf_counter()
        if gray.min() == gray.max():
            return {"invalid": "图像无对比度，请检查曝光"}
        result = screen(gray)
        result["ms"] = round(1000*(time.perf_counter()-start), 1)
        ok, encoded = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 96])
        if not ok:
            raise ValueError("预览编码失败")
        result["image"] = base64.b64encode(encoded).decode("ascii")
        return result


def main():
    station = Station()
    try:
        for line in sys.stdin:
            try:
                response = station.step(json.loads(line))
            except Exception as error:
                station.close()
                response = {"error": str(error)}
            print(json.dumps(response, ensure_ascii=True), flush=True)
    finally:
        station.close()


if __name__ == "__main__":
    main()
