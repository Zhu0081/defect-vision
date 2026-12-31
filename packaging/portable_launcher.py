"""Native Windows start/stop UI for the local Defect Vision web application.

The source entry point also supports headless smoke tests. No model weights or
production settings are bundled, and all service traffic stays on loopback.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import sys
import tempfile
import threading
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path

LOG = logging.getLogger("defectvision.portable")


@dataclass(frozen=True)
class Config:
    model_path: Path | None = None
    class_names: str = ""
    imgsz: str = ""


def local_app_dir() -> Path:
    return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "DefectVision"


def validate(config: Config) -> None:
    if config.model_path is None:
        return
    if config.model_path.suffix.lower() != ".onnx" or not config.model_path.is_file():
        raise ValueError("Choose an existing trusted local .onnx file.")
    if config.imgsz and (not config.imgsz.isdecimal() or int(config.imgsz) <= 0):
        raise ValueError("Input size must be a positive integer, or left blank.")


def service_environment(config: Config, data_dir: Path) -> dict[str, str]:
    from scripts.quick_demo import demo_environment
    env = demo_environment(data_dir)
    # The bundled app is isolated even if a development shell has inherited
    # its own model, labels, API token or remote database configuration.
    env.update({"DV_CLASS_NAMES": "", "DV_IMGSZ": "",
                "DV_REQUIRE_MODEL_LABELS": "0"})
    if config.model_path is not None:
        env.update({
            "DV_MODEL_PATH": str(config.model_path.resolve()),
            "DV_ALLOW_MOCK": "0",
            "DV_REQUIRE_MODEL_LABELS": "1",
            "DV_CLASS_NAMES": config.class_names,
            "DV_IMGSZ": config.imgsz,
        })
    # Model loader interprets absent size as automatic; do not use an empty int.
    return env


def configure(config: Config, data_dir: Path) -> None:
    validate(config)
    data_dir.mkdir(parents=True, exist_ok=True)
    env = service_environment(config, data_dir)
    for key, value in env.items():
        if key in {"DV_CLASS_NAMES", "DV_IMGSZ"} and not value:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


class Service:
    def __init__(self, config: Config, *, ready_file: Path | None = None,
                 stop_file: Path | None = None, open_browser: bool = True):
        self.config = config
        self.ready_file = ready_file
        self.stop_file = stop_file
        self.open_browser = open_browser
        self.stop_requested = threading.Event()
        self.ready = threading.Event()
        self.done = threading.Event()
        self.url: str | None = None
        self.error: str | None = None
        self.thread = threading.Thread(target=self._run, name="local-service", daemon=False)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_requested.set()

    def _monitor(self, server, data_dir: Path) -> None:
        announced = False
        try:
            while not self.done.is_set():
                if self.stop_requested.is_set() or (self.stop_file and self.stop_file.exists()):
                    server.should_exit = True
                    return
                if server.started and not announced:
                    announced = True
                    if self.ready_file:
                        tmp = self.ready_file.with_suffix(".tmp")
                        tmp.write_text(json.dumps({"url": self.url, "data_dir": str(data_dir)}),
                                       encoding="utf-8")
                        tmp.replace(self.ready_file)
                    self.ready.set()
                    if self.open_browser and self.url:
                        webbrowser.open(self.url)
                time.sleep(0.05)
        except Exception:
            LOG.exception("Browser/monitor failed")
            server.should_exit = True

    def _run(self) -> None:
        temp = None
        engine_dispose = None
        try:
            import uvicorn
            if self.config.model_path is None:
                temp = tempfile.TemporaryDirectory(prefix="defect-vision-portable-")
                data_dir = Path(temp.name)
            else:
                data_dir = local_app_dir() / "real-inspections"
            configure(self.config, data_dir)
            from src.service.main import app
            from src.service import db
            engine_dispose = lambda: db.get_engine().dispose()

            # Bind to a fresh and currently reserved loopback port.
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                self.url = f"http://127.0.0.1:{sock.getsockname()[1]}/"
                server = uvicorn.Server(uvicorn.Config(
                    app, log_config=None, access_log=False, lifespan="on",
                ))
                if self.stop_requested.is_set():
                    return
                threading.Thread(target=self._monitor, args=(server, data_dir),
                                 daemon=True, name="readiness-monitor").start()
                server.run(sockets=[sock])
                if not self.ready.is_set() and not self.stop_requested.is_set():
                    raise RuntimeError("Application failed to start; inspect the launcher log.")
        except (Exception, SystemExit) as exc:
            self.error = str(exc) or type(exc).__name__
            LOG.exception("Service failed to start or stopped unexpectedly")
        finally:
            try:
                if engine_dispose:
                    engine_dispose()
                if temp:
                    temp.cleanup()
            except Exception as exc:
                self.error = self.error or str(exc)
                LOG.exception("Failed to clean up local service")
            self.done.set()


def setup_logging() -> Path:
    from logging.handlers import RotatingFileHandler
    path = local_app_dir() / "launcher.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        handlers=[handler], force=True)
    # PyInstaller --windowed has no standard streams. Existing detector
    # diagnostics use print(), so logging is routed to a file instead.
    if sys.stdout is None:
        sys.stdout = open(path.parent / "launcher-console.log", "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = sys.stdout
    return path


def run_gui(log_path: Path) -> int:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    root = tk.Tk()
    root.title("Defect Vision")
    root.geometry("610x390")
    root.minsize(560, 370)
    content = ttk.Frame(root, padding=22)
    content.pack(fill="both", expand=True)
    content.columnconfigure(1, weight=1)
    ttk.Label(content, text="Defect Vision · 本地视觉检测", font=("Microsoft YaHei UI", 15, "bold")).grid(
        row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))
    ttk.Label(content, text="首次体验无需模型。真实模式请加载可信的兼容 ONNX 模型。",
              wraplength=540).grid(row=1, column=0, columnspan=3, sticky="w")
    mode = tk.StringVar(value="demo")
    model_path = tk.StringVar()
    labels = tk.StringVar()
    imgsz = tk.StringVar()
    state = tk.StringVar(value="未启动")
    service: Service | None = None
    closing = False

    demo_option = ttk.Radiobutton(content, text="模拟体验（结果不是真实检测，不可用于质检）", variable=mode,
                                  value="demo", command=lambda: set_mode())
    demo_option.grid(row=2, column=0, columnspan=3, sticky="w", pady=(10, 4))
    real_option = ttk.Radiobutton(content, text="真实模型（不含权重）", variable=mode,
                                  value="real", command=lambda: set_mode())
    real_option.grid(row=3, column=0, columnspan=3, sticky="w", pady=(0, 8))
    ttk.Label(content, text="ONNX 模型").grid(row=4, column=0, sticky="w", pady=4)
    model_entry = ttk.Entry(content, textvariable=model_path)
    model_entry.grid(row=4, column=1, sticky="ew", padx=8)

    def choose_model():
        selected = filedialog.askopenfilename(filetypes=[("ONNX model", "*.onnx")])
        if selected:
            model_path.set(selected)

    browse = ttk.Button(content, text="选择文件", command=choose_model)
    browse.grid(row=4, column=2, sticky="ew")
    ttk.Label(content, text="类别（英文逗号分隔）").grid(row=5, column=0, sticky="w", pady=4)
    labels_entry = ttk.Entry(content, textvariable=labels)
    labels_entry.grid(row=5, column=1, columnspan=2, sticky="ew", padx=(8, 0))
    ttk.Label(content, text="输入尺寸（可留空）").grid(row=6, column=0, sticky="w", pady=4)
    imgsz_entry = ttk.Entry(content, textvariable=imgsz)
    imgsz_entry.grid(row=6, column=1, columnspan=2, sticky="ew", padx=(8, 0))
    ttk.Label(content, text="类别留空时使用模型中的有序类别信息；没有该信息时必须提供类别。",
              wraplength=540).grid(row=7, column=0, columnspan=3, sticky="w", pady=6)

    def set_mode():
        enabled = mode.get() == "real" and service is None
        for widget in (model_entry, browse, labels_entry, imgsz_entry):
            widget.configure(state="normal" if enabled else "disabled")

    def start():
        nonlocal service
        if service is not None:
            return
        try:
            if mode.get() == "real":
                if not model_path.get().strip():
                    raise ValueError("请选择 ONNX 模型文件。")
                config = Config(Path(model_path.get()), labels.get().strip(), imgsz.get().strip())
            else:
                config = Config()
            validate(config)
            service = Service(config)
            start_button.configure(state="disabled")
            demo_option.configure(state="disabled")
            real_option.configure(state="disabled")
            set_mode()
            state.set("正在启动，浏览器将在服务就绪后自动打开…")
            service.start()
        except Exception as exc:
            messagebox.showerror("无法启动", str(exc))

    def reopen():
        if service and service.ready.is_set() and service.url and not service.done.is_set():
            webbrowser.open(service.url)

    def close():
        nonlocal closing
        if service is None or service.done.is_set():
            root.destroy()
        else:
            closing = True
            state.set("正在关闭服务…")
            service.stop()

    actions = ttk.Frame(content)
    actions.grid(row=8, column=0, columnspan=3, sticky="w", pady=(8, 8))
    start_button = ttk.Button(actions, text="启动并打开浏览器", command=start)
    start_button.pack(side="left", padx=(0, 8))
    open_button = ttk.Button(actions, text="重新打开浏览器", command=reopen, state="disabled")
    open_button.pack(side="left", padx=(0, 8))
    ttk.Button(actions, text="停止并退出", command=close).pack(side="left")
    ttk.Label(content, textvariable=state, wraplength=540).grid(row=9, column=0, columnspan=3, sticky="w")
    ttk.Label(content, text="运行日志：" + str(log_path), wraplength=540).grid(
        row=10, column=0, columnspan=3, sticky="w", pady=(6, 0))

    def poll():
        if service:
            if service.done.is_set():
                if closing:
                    root.destroy()
                    return
                open_button.configure(state="disabled")
                if service.error:
                    state.set("启动失败：" + service.error + "（详细信息见日志。关闭后重试。）")
                else:
                    state.set("服务已停止。关闭后可以重新启动。")
            elif service.ready.is_set() and not closing:
                state.set("服务已就绪：" + str(service.url))
                open_button.configure(state="normal")
        root.after(150, poll)

    root.protocol("WM_DELETE_WINDOW", close)
    set_mode()
    root.after(150, poll)
    root.mainloop()
    return 0


def main(argv: list[str] | None = None) -> int:
    # Allow direct invocation from a checked-out source tree.
    if not getattr(sys, "frozen", False):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="CI smoke-test mode (loopback only)")
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--classes", default="")
    parser.add_argument("--imgsz", default="")
    args = parser.parse_args(argv)
    log = setup_logging()
    if not args.headless:
        return run_gui(log)
    if not args.ready_file or not args.stop_file:
        parser.error("--headless requires --ready-file and --stop-file")
    config = Config(args.model, args.classes, args.imgsz)
    validate(config)
    service = Service(config, ready_file=args.ready_file, stop_file=args.stop_file,
                      open_browser=False)
    service.start()
    try:
        service.thread.join()
    except KeyboardInterrupt:
        service.stop()
        service.thread.join()
    return 1 if service.error else 0


if __name__ == "__main__":
    raise SystemExit(main())
