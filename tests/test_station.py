"""Offline station tests, including a loopback-only Modbus TCP device."""
from concurrent.futures import ThreadPoolExecutor
import socket
import struct

import cv2
import numpy as np
import pytest

from scripts.steel_worker import Station, read_exact, read_register
from src.service.steel import candidates


def exchange(reply):
    with socket.socket() as server, ThreadPoolExecutor(max_workers=1) as pool:
        server.bind(("127.0.0.1", 0))
        server.listen()
        server.settimeout(3)
        def respond():
            conn, _ = server.accept()
            with conn:
                conn.settimeout(2)
                request = read_exact(conn, 12)
                conn.sendall(reply[:5])
                conn.sendall(reply[5:])
                return request
        future = pool.submit(respond)
        try:
            return read_register("127.0.0.1", server.getsockname()[1], 7, 25)
        finally:
            assert future.result() == struct.pack(">HHHBBHH",1,0,6,7,3,25,1)


def test_fc03():
    assert exchange(struct.pack(">HHHBBBH",1,0,5,7,3,2,513)) == 513


@pytest.mark.parametrize("reply,reason", [
    (bytes.fromhex("000100000003078302"), "异常码"),
    (bytes.fromhex("0002000000050703020001"), "不匹配"),
    (bytes.fromhex("0001000000050703010001"), "长度"),
    (bytes.fromhex("0001000000050703"), "中断"),
])
def test_plc_error(reply, reason):
    with pytest.raises((ValueError, ConnectionError), match=reason):
        exchange(reply)


def test_rising_edge(steel_weights, monkeypatch):
    values = iter([1,1,0,1,1,0,1])
    monkeypatch.setattr("scripts.steel_worker.read_register", lambda *args: next(values))
    station = Station()
    monkeypatch.setattr(station, "acquire", lambda *args: np.tile(np.arange(200,dtype=np.uint8), (200,1)))
    job = dict(kind="camera",path="0",plc=["127.0.0.1",502,1,0])
    assert ["image" in station.step(job) for _ in range(7)] == [False,False,False,True,False,False,True]


def test_missing_camera(monkeypatch):
    class Missing:
        def isOpened(self): return False
        def release(self): pass
    monkeypatch.setattr(cv2,"VideoCapture",lambda _:Missing())
    station = Station()
    with pytest.raises(OSError):
        station.step(dict(kind="camera",path="0"))
    assert station.capture is None


def test_video_and_end(steel_weights, tmp_path):
    path = str(tmp_path/"sample.avi")
    writer = cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*"MJPG"),10,(320,200))
    assert writer.isOpened()
    for y in [25,80,155]:
        frame = np.full((200,320,3), 45,np.uint8)
        frame[y:y+6,70:245,:] = 210
        writer.write(frame)
    writer.release()
    station = Station()
    job = dict(kind="video",path=path)
    try:
        for _ in range(3):
            item = station.step(job)
            assert item["width"] == item["height"] == 200
            assert len(item["boxes"]) == len(item["spans_px"])
        assert station.step(job) == {"eof":True}
        assert station.capture is None
    finally:
        station.close()


def test_oriented_dimensions():
    image = np.full((200,200),50,np.uint8)
    image[50:56,30:170] = 230
    (_, (long, short)), = candidates(image)
    assert 135 <= long <= 145 and 4 <= short <= 8
    assert candidates(image.T)[0][1] == [long,short]

def test_blank_is_not_a_negative(monkeypatch):
    station = Station()
    monkeypatch.setattr(station, "acquire", lambda *args: np.zeros((200,200), np.uint8))
    result = station.step(dict(kind="video", path="mock"))
    assert "invalid" in result and "scratch" not in result


def test_six_class_mapping(steel_weights, monkeypatch):
    from src.service import steel
    gray = np.tile(np.arange(200,dtype=np.uint8), (200,1))
    logits = np.array([1,1,-1,-1,-1,-1])
    heat = np.full((6,12,12), -1.)
    heat[0,1:4,3:5] = 1
    heat[1,4:7,5:9] = 1
    monkeypatch.setattr(steel, 'texture_predictions', lambda image: (logits,heat))
    monkeypatch.setattr(steel, 'location_predictions', lambda image, size=128: np.full((6,5,size//8,size//8),-4,np.float32))
    r = steel.screen(gray)
    assert {'龟裂','夹杂'} <= set(r['labels'])
    assert len(r['boxes']) == len(r['box_labels']) == len(r['spans_px'])
    assert all(tag in r['labels'] for tag in r['box_labels'])


def test_sample_categories(steel_weights, client):
    from pathlib import Path
    from src.service.steel import CODES, NAMES
    folder = Path(__file__).resolve().parents[1]/'data/public/neu-det/samples'
    if not folder.exists():
        pytest.skip("NEU validation images are optional")
    for code,name in zip(CODES,NAMES):
        image = folder/(code + ('_242.jpg' if code=='inclusion' else '_241.jpg'))
        r = client.post('/steel/screen', files={'file': ('anonymous.jpg',image.read_bytes())})
        assert r.status_code==200
        data=r.json()
        assert name in data['labels'] and name in data['box_labels']
        assert data['model']=='steel-six-v2'
        assert len(data['boxes'])==len(data['box_labels'])==len(data['spans_px'])


@pytest.mark.parametrize("sample,expected", [
    ("patches_249", {"夹杂","斑块"}),
    ("pitted_surface_291", {"斑块","麻点"}),
])
def test_mixed_steel_defects(steel_weights, client, sample, expected):
    from pathlib import Path
    file = Path(__file__).resolve().parents[1]/"data/public/neu-det/samples"/(sample+".jpg")
    if not file.exists():
        pytest.skip("Local NEU samples not installed")
    response = client.post("/steel/screen", files={"file": ("test.jpg", file.read_bytes())})
    assert response.status_code == 200
    row = response.json()
    assert set(row["labels"]) == set(row["box_labels"]) == expected
    for l,t,r,b in row["boxes"]:
        assert 0 <= l < r <= row["width"] and 0 <= t < b <= row["height"]


def test_secondary_label_requires_local_evidence():
    from src.service.steel import decide
    logits = np.array([-4,-.4,-.2,2,-4,-3])
    coarse = np.full((6,5,16,16),-3.)
    fine = np.full((6,5,20,20),-3.)
    assert decide(logits,coarse,fine,False).tolist() == [False,False,False,True,False]
    coarse[1:3,0,5,5] = .2
    fine[1:3,0,6,6] = .1
    assert decide(logits,coarse,fine,False).tolist() == [False,True,True,True,False]


def test_duplicate_regions_and_rectangular_scaling():
    from src.service.steel import combine
    box = np.array([.2,.1,.4,.5])
    merged = combine([(1.,box),(.6,box)],[(.8,box)],400,200)
    assert merged == [[80,20,160,100]]
