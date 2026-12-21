"""Evaluate steel-v2 against NEU-DET validation XML, with one-to-one matching."""
from pathlib import Path
import sys
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import csv

import cv2
import numpy as np
from src.service.steel import screen_scratch as screen


def iou(a, b):
    x, y, r, d = a
    u, v, s, t = b
    inter = max(0, min(r, s)-max(x, u)) * max(0, min(d, t)-max(y, v))
    return inter / ((r-x)*(d-y) + (s-u)*(t-v) - inter)


def matches(boxes, truth):
    pairs = sorted(((iou(a, b), i, j) for i, a in enumerate(boxes)
                    for j, b in enumerate(truth)), reverse=True)
    used, found = set(), set()
    for overlap, i, j in pairs:
        if overlap >= .5 and i not in used and j not in found:
            used.add(i)
            found.add(j)
    return len(found)


def evaluate(z, output):
    annotations = {Path(n).stem: n for n in z.namelist() if n.endswith('.xml')}
    writer = csv.writer(output)
    writer.writerow(['file','expected','predicted','rotated','truth_boxes','proposals','matched_iou50'])
    rows = []
    for n in sorted(z.namelist()):
        if '/validation/images/' not in n or not n.endswith('.jpg'):
            continue
        xml = ET.fromstring(z.read(annotations[Path(n).stem]))
        truth = []
        for obj in xml.findall('object'):
            if obj.findtext('name').strip() == 'scratches':
                x,y,r,d = [int(obj.findtext('bndbox/'+k)) for k in ('xmin','ymin','xmax','ymax')]
                truth.append([x-1,y-1,r,d])
        image = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), 0)
        pred = screen(image)
        boxes = pred['boxes']
        rotated = screen(cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE))
        row = [int(bool(truth)), int(pred['scratch']), int(rotated['scratch']),
               len(truth), len(boxes), matches(boxes, truth)]
        writer.writerow([Path(n).name, *row])
        rows.append(row)
    data = np.array(rows)
    for i in (1, 2):
        print('TN FP FN TP', np.bincount(data[:, 0]*2+data[:, i], minlength=4))
    print('truth proposals matched', data[:, 3:].sum(0))


if __name__ == '__main__':
    with ZipFile(sys.argv[1]) as archive, open(sys.argv[2], 'w', newline='') as out:
        evaluate(archive, out)
