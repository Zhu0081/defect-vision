"""Run from project root with python -m scripts.train_steel path/to/neu.zip"""
import sys
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from src.service.steel import features


def samples(z, split):
    labels = {Path(n).stem: n for n in z.namelist() if n.endswith(".xml")}
    for name in sorted(z.namelist()):
        if not name.startswith(f"NEU-DET/{split}/images/") or not name.endswith(".jpg"):
            continue
        xml = z.read(labels[Path(name).stem])
        target = int(any(o.text.strip() == "scratches" for o in ET.fromstring(xml).findall("object/name")))
        img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), 0)
        yield name, features(img), target


if __name__ == "__main__":
    with ZipFile(sys.argv[1]) as z:
        _, x, y = zip(*samples(z, "train"))
        names, test, truth = zip(*samples(z, "validation"))

    from src.service.steel import kernel, symmetric_score
    x = np.array(x, float)
    mean, scale = x.mean(0), x.std(0).clip(1e-6)
    basis = (x - mean) / scale
    weights = np.linalg.solve(kernel(basis, basis) + .05*np.eye(len(y)), np.array(y))
    model = dict(mean=mean, scale=scale, basis=basis, weights=weights)
    np.savez_compressed("src/service/steel.npz", **model)
    pred = symmetric_score(np.array(test), model) >= .5
    print(len(y), sum(y), len(truth), sum(truth))
    print(np.histogram2d(truth, pred, bins=[[-.5,.5,1.5]]*2)[0])
    for name, t, p in zip(names, truth, pred):
        if t != p:
            print(name, t, p)

