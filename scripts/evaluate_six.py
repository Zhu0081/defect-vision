"""Run python -m scripts.evaluate_six data/public/neu-det/neu.zip reports/steel_six.csv"""
import csv
from pathlib import Path
import sys
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from src.service.steel import screen, CODES, NAMES
from scripts.evaluate_steel import matches


def evaluate(z, output):
    annotations={Path(n).stem:n for n in z.namelist() if n.endswith(".xml")}
    writer=csv.writer(output)
    writer.writerow(["file","expected","prediction","boxes","matches_iou50"])
    counts=np.zeros((6,6),int)
    exact=total=0
    for n in sorted(z.namelist()):
        if "/validation/images/" not in n or not n.endswith(".jpg"):
            continue
        xml=ET.fromstring(z.read(annotations[Path(n).stem]))
        target={k:[] for k in NAMES}
        for obj in xml.findall("object"):
            label=NAMES[CODES.index(obj.findtext("name").strip())]
            l,t,r,b=[int(obj.findtext("bndbox/"+k)) for k in ("xmin","ymin","xmax","ymax")]
            target[label].append([l-1,t-1,r,b])
        image=cv2.imdecode(np.frombuffer(z.read(n),np.uint8),0)
        result=screen(image)
        expected=[k for k in NAMES if target[k]]
        labels=result["labels"]
        total+=1
        exact+=set(labels)==set(expected)
        hits=0
        for i,k in enumerate(NAMES):
            boxes=[b for tag,b in zip(result["box_labels"],result["boxes"]) if tag==k]
            a,p=k in expected,k in labels
            matched=matches(boxes,target[k])
            counts[i]+=[a,a and p,p and not a,len(target[k]),len(boxes),matched]
            hits+=matched
        writer.writerow([Path(n).name,"+".join(expected),"+".join(labels),len(result["boxes"]),hits])
    print("exact",exact,total,"actual TP FP truth_boxes proposals matched")
    for name,row in zip(CODES,counts):
        print(name,*row)


if __name__=="__main__":
    with ZipFile(sys.argv[1]) as z,open(sys.argv[2],"w",encoding="utf-8-sig",newline="") as out:
        evaluate(z,out)
