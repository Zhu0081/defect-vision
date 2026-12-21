"""NEU-DET steel texture screening. Candidate regions only, no pass/fail."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


def features(image):
    gray = cv2.resize(image, (200, 200), interpolation=cv2.INTER_AREA)
    values = []
    for sigma in (0.8, 2, 4):
        smooth = cv2.GaussianBlur(gray, (0, 0), sigma)
        x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
        y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
        mag, angle = cv2.cartToPolar(x, y)
        bins = np.rint(angle * (12 / np.pi)).astype(int) % 12
        hist = np.bincount(bins.ravel(), weights=mag.ravel()**2, minlength=12)
        values.extend(sorted(hist / max(hist.sum(), 1)))
        values.extend(np.percentile(mag, [50, 90, 99, 99.9]) / 100)
        # Concentration of strong edges along a row or column.
        for axis in (0, 1):
            profile = mag.mean(axis=axis)
            values.extend(np.percentile(profile, [50, 95, 100]) / (1 + profile.mean()))
    return np.array(values, np.float32)

def kernel(a, b):
    dist = (a*a).sum(1)[:, None] + (b*b).sum(1) - 2 * (a @ b.T)
    return np.exp(-np.maximum(dist, 0) / a.shape[1])


def score(x, model):
    z = (x - model["mean"]) / model["scale"]
    return kernel(z, model["basis"]) @ model["weights"]


def symmetric_score(x, model):
    # At each scale the last six values encode row and column profile statistics.
    swapped = x.reshape(-1, 3, 22).copy()
    swapped[:, :, 16:19], swapped[:, :, 19:] = (
        swapped[:, :, 19:].copy(), swapped[:, :, 16:19].copy())
    return (score(x, model) + score(swapped.reshape(x.shape), model)) / 2


def candidates(gray):
    """Group bright elongated responses into review regions, not edge measurements."""
    height, width = gray.shape
    small = cv2.resize(gray, (200, 200), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (3, 3), 0)
    top = cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    mask = (top > max(5, top.mean() + 1.7 * top.std())).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes = []
    for index, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if max(w, h) < 28 or area < 55 or max(w, h) < 1.6 * min(w, h):
            continue
        # Add context around thin bright cores. Right and bottom are exclusive.
        left, upper = max(0, x-6), max(0, y-6)
        right, lower = min(200, x+w+6), min(200, y+h+6)
        points = cv2.findNonZero((labels == index).astype(np.uint8)).astype(np.float32)
        points *= np.array([width / 200, height / 200], np.float32)
        long_side, short_side = sorted(cv2.minAreaRect(points)[1], reverse=True)
        box = [left*width//200, upper*height//200,
                      (right*width+199)//200, (lower*height+199)//200]
        boxes.append((box, [round(long_side, 2), round(short_side, 2)]))
    return sorted(boxes, key=lambda b: (b[0][1], b[0][0]))


def regions(gray):
    return [box for box, _ in candidates(gray)]


def screen_scratch(gray):
    if gray.min() == gray.max():
        raise ValueError("图像无对比度，请检查曝光")
    result = symmetric_score(features(gray)[None, :], load_model())[0]
    scratch = bool(result >= .5)
    items = candidates(gray) if scratch else []
    return {"scratch": scratch, "model": "steel-ridge-v2",
            "boxes": [box for box, _ in items],
            "spans_px": [span for _, span in items],
            "width": gray.shape[1], "height": gray.shape[0]}


@lru_cache(maxsize=1)
def load_model():
    with np.load(Path(__file__).with_name("steel.npz"), allow_pickle=False) as archive:
        return dict(archive)


NAMES = ("龟裂", "夹杂", "斑块", "麻点", "氧化皮压入", "划痕")
CODES = ("crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches")


@lru_cache(maxsize=3)
def texture_model(filename="steel6.onnx"):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    path = Path(__file__).with_name(filename)
    if not path.is_file():
        raise FileNotFoundError(filename)
    return ort.InferenceSession(str(path), options,
                                providers=["CPUExecutionProvider"])


def texture_predictions(gray):
    img = cv2.resize(gray, (96,96), interpolation=cv2.INTER_AREA).astype(np.float32)
    logits, maps = [], []
    for k in range(4):
        a = np.ascontiguousarray(np.rot90(img, k))[None,None]
        cls, heat = texture_model().run(None, {"gray":a})
        logits.append(cls[0])
        maps.append(np.rot90(heat[0], -k, axes=(1,2)))
    return np.mean(logits, axis=0), np.mean(maps, axis=0)


def texture_boxes(heat, width, height):
    mask = (heat > 0).astype(np.uint8)
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    for x,y,w,h,area in stats.tolist():
        if area >= 2:
            yield [x*width//12, y*height//12, ((x+w)*width+11)//12, ((y+h)*height+11)//12]


def location_predictions(gray, size=128):
    filename = "regions6.onnx" if size==128 else "fine6.onnx"
    image = cv2.resize(gray, (size,size), interpolation=cv2.INTER_AREA).astype(np.float32)
    predictions = []
    for flip_y, flip_x in ((1,1), (1,-1), (-1,1), (-1,-1)):
        batch = np.ascontiguousarray(image[::flip_y, ::flip_x])[None,None]
        pred = texture_model(filename).run(None, {"gray":batch})[0][0]
        pred[:,1] *= flip_x
        pred[:,2] *= flip_y
        predictions.append(pred[:, :, ::flip_y, ::flip_x])
    return np.mean(predictions, axis=0)


def overlap(a, b):
    x,y,r,d = a
    u,v,s,t = b
    inter = max(0, min(r,s)-max(x,u))*max(0,min(d,t)-max(y,v))
    return inter/max(1e-9,(r-x)*(d-y)+(s-u)*(t-v)-inter)


def votes(pred, floor=-1.25):
    """Decode local maxima into normalized rectangles before merging scales."""
    logits = pred[0]
    n = logits.shape[0]
    maxima = (logits >= cv2.dilate(logits, np.ones((3,3),np.uint8))) & (logits > floor)
    result = []
    for y,x in zip(*np.where(maxima)):
        score,dx,dy,lw,lh = pred[:,y,x]
        w,h = np.exp(np.clip([lw,lh],-3,1.5))*2.5
        cx,cy = x+.5+dx*2, y+.5+dy*2
        box = np.array([cx-w,cy-h,cx+w,cy+h])/n
        result.append((float(logits[y,x]),np.clip(box,0,1)))
    return result


def suppress(candidates, width, height, limit=.42):
    boxes=[]
    for _,raw in sorted(candidates,key=lambda item:-item[0]):
        box=np.rint(raw*[width,height,width,height]).astype(int).tolist()
        l,t,r,b=box
        if r>l and b>t and all(overlap(box,other)<limit for other in boxes):
            boxes.append(box)
    return boxes


def combine(primary, fine, width, height, floor=-1., weight=.4):
    """Average aligned boxes. Avoid snapping a large region to an adjacent speck."""
    mixed=[]
    for logit, box in primary:
        if not fine:
            mixed.append((logit,box))
            continue
        other, candidate=max(fine, key=lambda item: overlap(box,item[1]))
        agreement=overlap(box,candidate)
        if agreement >= .30:
            mixed.append((.65*logit+.35*other,box*(1-weight)+candidate*weight))
        else:
            mixed.append((logit-.22,box))
    for logit,box in fine:
        if logit>-.45 and all(overlap(box,b)<.3 for _,b in primary):
            mixed.append((logit-.2,box))
    return suppress([(v,b) for v,b in mixed if v>floor],width,height)


def decide(logits, coarse, fine, scratch):
    """Keep primary predictions. Require spatial evidence for secondary defects."""
    selected = logits[:5] >= 0
    a, b = coarse[:,0].max((1,2)), fine[:,0].max((1,2))
    if not scratch and logits[1] >= -1.1 and a[1] > -.5 and b[1] > -.8:
        selected[1] = True
    if logits[2] >= -1.8 and (a[2] >= 0 or b[2] >= -.5 or
                              (logits[2] >= -.5 and max(a[2],b[2]) >= -1.3)):
        selected[2] = True
    return selected


def refine_streaks(out, pred):
    # Preserve the original bright-core dimensions; only refine the review window.
    proposed=suppress(votes(pred,-1.5),out["width"],out["height"])
    if not proposed or not out["boxes"]:
        return
    pairs=[]
    for box,span in zip(out["boxes"],out["spans_px"]):
        alt=max(proposed,key=lambda other:overlap(box,other))
        if overlap(box,alt)>.2:
            merged=np.rint((np.array(box)+np.array(alt))*.5).astype(int).tolist()
            if merged[0]<merged[2] and merged[1]<merged[3]:
                pairs.append((merged,span))
    if pairs:
        out["boxes"],out["spans_px"]=map(list,zip(*pairs))


def screen(gray):
    out=screen_scratch(gray)
    width,height=out["width"],out["height"]
    logits,maps=texture_predictions(gray)
    coarse=location_predictions(gray)
    if out["scratch"]:
        refine_streaks(out,coarse[5])
    fine=location_predictions(gray,160) if logits[1]>=-1.1 or logits[2]>=-1.8 else None
    selected=decide(logits,coarse,fine,out["scratch"]) if fine is not None else logits[:5]>=0
    labels=["划痕"] if out["scratch"] else []
    tags=["划痕"]*len(out["boxes"])
    for i in np.argsort(-logits[:5]):
        if not selected[i]:
            continue
        labels.append(NAMES[i])
        if i in (1,2):
            regions=combine(votes(coarse[i],-1.6),votes(fine[i],-1.6),width,height,
                            floor=-.8 if i==1 else -.9,weight=.4 if i==1 else .2)
        elif i==0:
            transposed=location_predictions(gray.T)[i].transpose(0,2,1)[[0,2,1,4,3]]
            regions=suppress(votes((coarse[i]+transposed)*.5,-1.),width,height)
        else:
            regions=suppress(votes(coarse[i]),width,height)
        for box in regions or texture_boxes(maps[i],width,height):
            l,t,r,b=box
            out["boxes"].append(box)
            out["spans_px"].append([r-l,b-t])
            tags.append(NAMES[i])
    out.update(model="steel-six-v2",labels=labels,box_labels=tags)
    return out
