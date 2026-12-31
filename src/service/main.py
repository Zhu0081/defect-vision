#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""缺陷检测服务（FastAPI）。

启动（在 F:\\defect-vision 目录下）：
    python -m uvicorn src.service.main:app --reload --port 8000

打开：
    http://127.0.0.1:8000/          ← 上传页面（手点就能测）
    http://127.0.0.1:8000/docs      ← 自动生成的接口文档（面试演示用这个）

这个文件里值得对着 JD 讲的东西：
    - 启动时建表（lifespan）而不是每次请求都建
    - 上传大小/格式双重校验，错误码分明 400/413
    - CPU 推理扔进线程池，不阻塞事件循环
    - 一次事务写「主表 + 明细表」
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import (Depends, FastAPI, File, Form, Header, HTTPException,
                     UploadFile)
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import config, db, llm, schemas
from .detector import build_detector

# 结构化日志：时间、级别、来源、消息。
# 为什么不用 print：容器里排障时，print 没有时间戳也没有级别，
# 出问题只能靠猜；logging 还能通过 DV_LOG_LEVEL 一行改成 DEBUG。
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(name)s | %(message)s",
)
log = logging.getLogger("defect")

# 前端是纯静态单页（一个 html + 内联 css/js），不需要 node/打包工具。
# 放成独立文件而不是 python 字符串，改样式不用碰后端代码。
STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时做的事：建目录、建表、加载模型。只做一次，不是每个请求做一次。"""
    app.state.detector = build_detector(config.MODEL_PATH, conf=config.DEFAULT_CONF)
    db_name = db.init_db()
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    app.state.db_name = db_name
    log.info(
        "[startup] 数据库=%s 模型=%s mock=%s 上传目录=%s",
        db_name, app.state.detector.name, app.state.detector.is_mock, config.UPLOAD_DIR,
    )
    yield
    log.info("[shutdown] bye")


app = FastAPI(
    title="工业缺陷视觉检测服务",
    version="0.1.0",
    description="上传一张工件图 → 返回缺陷框与判定结果，并落库。",
    lifespan=lifespan,
)

# /static/... 留给以后放 js/css/图片；现在页面是单文件，先占位
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> FileResponse:
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=500, detail=f"前端文件缺失：{INDEX_HTML}")
    return FileResponse(str(INDEX_HTML), media_type="text/html; charset=utf-8")


@app.get("/health", response_model=schemas.HealthResponse)
def health() -> schemas.HealthResponse:
    det = app.state.detector
    return schemas.HealthResponse(
        status="ok",
        db=app.state.db_name,
        model_name=det.name,
        is_mock=det.is_mock,
        upload_dir=str(config.UPLOAD_DIR),
        model_type=det.model_type,
        class_names=list(det.labels),
        imgsz=det.imgsz,
        model_sha=det.model_sha,
    )


def require_token(x_api_token: str | None = Header(default=None)) -> None:
    """会改数据的接口的令牌校验。

    `DV_API_TOKEN` 没设（默认）= 不校验，本机演示直接用；
    设了值以后必须带 `X-API-Token: <值>`，否则 401。

    为什么只拦"会改数据"的接口：演示时面试官要能直接打开页面看历史、看统计，
    如果连查询都要 token，现场演示会变成"先翻环境变量"。
    """
    if not config.API_TOKEN:
        return
    if (x_api_token or "").strip() != config.API_TOKEN:
        raise HTTPException(
            status_code=401,
            detail="缺少或错误的 X-API-Token（服务端设置了 DV_API_TOKEN）",
        )


async def decode_upload(file: UploadFile, mode: int) -> np.ndarray:
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    too_big = f"文件超过 {config.MAX_UPLOAD_MB} MB"

    # Content-Length 包含整个表单。先检查解析器统计的文件大小，再限量读取。
    if file.size is not None and file.size > limit:
        raise HTTPException(status_code=413, detail=too_big)
    raw = await file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(status_code=413, detail=too_big)

    if not raw:
        raise HTTPException(status_code=400, detail="空文件")

    try:
        img = await run_in_threadpool(cv2.imdecode, np.frombuffer(raw, np.uint8), mode)
    except cv2.error as exc:
        raise HTTPException(status_code=400, detail="图像解码失败，请检查文件格式和尺寸") from exc
    if img is None:
        raise HTTPException(status_code=400, detail="不是可解码的图像（jpg/png？）")

    return img


@app.post("/steel/screen", dependencies=[Depends(require_token)])
async def screen_steel(file: UploadFile = File(...)):
    """钢带纹理离线复核，不写入生产判定表。"""
    from .steel import screen
    gray = await decode_upload(file, cv2.IMREAD_GRAYSCALE)
    try:
        return await run_in_threadpool(screen, gray)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="缺少钢带模型，请按 docs/steel-six.md 准备权重") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/detect", response_model=schemas.DetectResponse,
          dependencies=[Depends(require_token)])
async def detect(
    file: UploadFile = File(..., description="待检测图像（jpg/png）"),
    batch_id: str | None = Form(None, description="批次号，不传自动生成"),
    part_id: str | None = Form(None, description="工件件号"),
    light: str | None = Form(None, description="光源：top/side/back"),
    conf: float = Form(config.DEFAULT_CONF, ge=0.0, le=1.0, description="置信度阈值"),
) -> schemas.DetectResponse:
    t0 = time.perf_counter()

    img = await decode_upload(file, cv2.IMREAD_COLOR)

    # 推理是 CPU 密集的，必须丢线程池，否则会卡住整个事件循环
    det = app.state.detector
    # conf 必须传进去：之前这里漏了这个参数，导致页面上的「阈值」输入框
    # 收得到、校验得到，但完全不影响结果（一个纯粹的装饰品）。
    try:
        detections = await run_in_threadpool(det.predict, img, conf)
    except Exception:
        log.exception("[detect] 推理失败，未生成判定")
        raise HTTPException(status_code=503, detail="模型推理失败，未生成判定或检测记录") from None

    # 落盘：按日期分目录，避免一个目录几万张图
    day = datetime.now().strftime("%Y%m%d")
    sub = config.UPLOAD_DIR / day
    sub.mkdir(parents=True, exist_ok=True)
    name = f"{uuid.uuid4().hex[:16]}.jpg"
    path = sub / name
    # cv2.imwrite 在部分 Windows 环境无法处理含中文等 Unicode 的路径。
    # 先编码到内存，再由 pathlib 写本地文件，不依赖 OpenCV 的路径编码。
    try:
        ok, encoded = await run_in_threadpool(
            cv2.imencode, ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92]
        )
        if not ok:
            raise OSError("JPEG encoding failed")
        await run_in_threadpool(path.write_bytes, encoded.tobytes())
    except (OSError, cv2.error):
        path.unlink(missing_ok=True)
        log.exception("[detect] 图像写入失败")
        raise HTTPException(status_code=500, detail="图像写入失败") from None

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    items = [
        {"label": d.label, "score": d.score, "x1": d.box[0], "y1": d.box[1],
         "x2": d.box[2], "y2": d.box[3],
         "polygon": [list(p) for p in d.polygon] if d.polygon else [],
         # 断续划痕会拆成多段：polygon 只给最大那段（兼容老字段），polygons 给全部
         "polygons": [[list(p) for p in ring] for ring in (d.polygons or ())]
         if d.polygon else []}
        for d in detections
    ]
    verdict = "ng" if items else "ok"
    max_score = max((d.score for d in detections), default=0.0)

    # 只生成一次，落库和返回必须用同一个值（否则返回的批次号对不上库里的）
    bid = batch_id or f"B{datetime.now():%Y%m%d%H%M%S}"

    # 落盘路径：能相对项目根就存相对路径（仓库搬家不失效），
    # 上传目录被指到项目外面（比如挂了个外部卷）就存绝对路径。
    # 以前这里直接 relative_to()，一旦 DV_UPLOAD_DIR 在项目外就抛 ValueError → 500。
    try:
        stored_path = str(path.relative_to(config.BASE_DIR)).replace("\\", "/")
    except ValueError:
        stored_path = str(path).replace("\\", "/")

    try:
        iid = await run_in_threadpool(
            db.save_inspection,
            batch_id=bid,
            filename=file.filename or name,
            image_path=stored_path,
            part_id=part_id,
            light=light,
            model_name=det.name,
            is_mock=det.is_mock,
            verdict=verdict,
            n_defects=len(items),
            max_score=float(max_score),
            latency_ms=latency_ms,
            items=items,
            # 可追溯三件套：哪份权重、多大输入、什么阈值。
            # 少任何一个，「这条记录能不能复现」都答不上来。
            model_sha=getattr(det, "model_sha", None),
            imgsz=getattr(det, "imgsz", None),
            conf_thr=conf,
        )
    except Exception:
        # 图已经写进磁盘、库却没写成功 → 这会留下「孤儿文件」：
        # 磁盘上有一张没人认领的图，越积越多。所以失败时把它删掉。
        path.unlink(missing_ok=True)
        log.exception("[detect] 落库失败，已删除刚写入的图片 %s", path)
        raise HTTPException(status_code=500, detail="保存检测记录失败") from None

    log.info(
        "[detect] id=%s verdict=%s 缺陷=%d 耗时=%.1fms 模型=%s",
        iid, verdict, len(items), latency_ms, det.name,
    )

    return schemas.DetectResponse(
        inspection_id=iid,
        batch_id=bid,
        verdict=verdict,
        n_defects=len(items),
        max_score=float(max_score),
        latency_ms=latency_ms,
        model_name=det.name,
        is_mock=det.is_mock,
        items=[
            schemas.DefectItem(label=i["label"], score=i["score"],
                               box=[i["x1"], i["y1"], i["x2"], i["y2"]],
                               polygon=i.get("polygon") or [],
                               polygons=i.get("polygons") or [])
            for i in items
        ],
        image_url=f"/image/{iid}",
    )


@app.get("/records", response_model=list[schemas.RecordOut])
def list_records(limit: int = 20) -> list[dict]:
    limit = max(1, min(limit, 200))
    return db.list_inspections(limit=limit)


@app.get("/records/{iid}", response_model=schemas.RecordOut)
def get_record(iid: int) -> dict:
    row = db.get_inspection(iid)
    if row is None:
        raise HTTPException(status_code=404, detail=f"没有 id={iid} 的记录")
    return row


@app.post("/records/{iid}/report", response_model=schemas.AiReportOut, tags=["AI"],
          dependencies=[Depends(require_token)])
async def make_ai_report(iid: int, force: bool = False) -> schemas.AiReportOut:
    """给一次检测生成中文报告。

    两个设计点（面试会问的那种）：

    1. **默认走缓存**。报告生成一次要花钱（token）也要时间（1~3 秒），
       同一条检测重复点按钮不该重复付费。要重新生成就带 ?force=true。
    2. **调用的是异步函数，但数据库是同步的** —— 所以数据库操作必须走
       run_in_threadpool，否则会卡住整个事件循环（和 /detect 里推理同一回事）。
    """
    row = await run_in_threadpool(db.get_inspection, iid)
    if row is None:
        raise HTTPException(status_code=404, detail=f"没有 id={iid} 的记录")

    # 已经生成过就直接返回，不重复花钱
    if (row.get("ai_report") and not force
            and (not row.get("is_mock") or "Mock 模拟报告（非真实检测）" in row["ai_report"])):
        log.info("[report] id=%s 命中缓存（source=%s）", iid, row.get("ai_report_source"))
        return schemas.AiReportOut(
            inspection_id=iid,
            text=row["ai_report"],
            source=row.get("ai_report_source") or "template",
            model=None,
            latency_ms=0.0,
            cached=True,
        )

    summary = await run_in_threadpool(db.report_summary)
    result = await llm.generate_report(row, summary)

    await run_in_threadpool(db.save_ai_report, iid, result.text, result.source)
    log.info("[report] id=%s source=%s 耗时=%.0fms", iid, result.source, result.latency_ms)

    return schemas.AiReportOut(
        inspection_id=iid,
        text=result.text,
        source=result.source,
        model=result.model,
        latency_ms=result.latency_ms,
        cached=False,
    )


@app.get("/image/{iid}", include_in_schema=False)
def get_image(iid: int) -> FileResponse:
    row = db.get_inspection(iid)
    if row is None:
        raise HTTPException(status_code=404, detail=f"没有 id={iid} 的记录")
    p = Path(row["image_path"])
    if not p.is_absolute():
        p = config.BASE_DIR / p
    if not p.exists():
        raise HTTPException(status_code=404, detail="图片文件已不存在")
    return FileResponse(str(p), media_type="image/jpeg")


@app.get("/stats", response_model=list[schemas.StatsRow])
def stats() -> list[dict]:
    return db.stats_by_light()


@app.post("/maintenance/backfill-gt", tags=["维护"],
          dependencies=[Depends(require_token)])
def backfill_gt() -> dict:
    """按文件名把真值补进 gt_verdict。幂等：重复调用不会覆盖已经填过的行。"""
    return db.backfill_gt()


@app.get("/report", tags=["统计"])
def report(
    since: str | None = None,
    model: str | None = None,
    model_sha: str | None = None,
) -> dict:
    """混淆矩阵 + 漏检率/过杀率 + 节拍分位数 —— 产线要看的就是这几个数。

    三个可选过滤，回答「这个成绩是谁的」：

        /report                          全历史（默认）
        /report?since=2026-11-14         只要这天之后（按**本地时间**理解）
        /report?model=onnx:best.onnx     只要这个**文件名**跑的（会混版本！）
        /report?model_sha=ab12cd34ef56   只要这**份权重内容**跑的（唯一可信）

    model 和 model_sha 的区别必须讲清楚：
        文件名会复用 —— 每次训练导出的都叫 best.onnx，所以 ?model= 会把
        v1~v4 四版权重的记录混在一起算。要判断「这个数字属于哪版权重」，
        只能按内容摘要筛。老记录没有摘要（NULL），显示「未知」，不猜。

    为什么要过滤：库里什么时期的记录都有。换模型前留着的失败样本
    会一直算在当前模型头上 —— 实测全历史漏检 19.39%，
    但只看当前模型上线后的记录是 0%。数字必须带口径才有意义。
    """
    since_dt = None
    if since:
        try:
            since_dt = datetime.fromisoformat(since)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="since 格式不对，用 2026-11-14 或 2026-11-14T08:00:00",
            ) from None
    return db.report_summary(
        since=since_dt, model=model or None, model_sha=model_sha or None
    )
