"""Start the actual inspection web app with isolated, synthetic Mock results."""

from __future__ import annotations

import argparse
import os
import socket
import sys
import tempfile
import threading
import time
import webbrowser
from pathlib import Path


def demo_environment(root: Path) -> dict[str, str]:
    """Override production settings before importing the app."""
    return {
        "DV_DATA_DIR": str(root),
        "DV_UPLOAD_DIR": str(root / "uploads"),
        "DV_DATABASE_URL": f"sqlite:///{(root / 'demo.db').as_posix()}",
        "DV_MODEL_PATH": str(root / "absent-model.onnx"),
        "DV_ALLOW_MOCK": "1",
        "DV_API_TOKEN": "",
        "DV_LLM_API_KEY": "",
        "DV_DEFAULT_CONF": "0.25",
        "DV_MAX_UPLOAD_MB": "16",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import uvicorn

    with tempfile.TemporaryDirectory(prefix="defect-vision-demo-") as directory:
        os.environ.update(demo_environment(Path(directory)))
        from src.service.main import app
        from src.service import db

        # Reserve an available loopback port: never use an existing production server.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{sock.getsockname()[1]}/"
            server = uvicorn.Server(uvicorn.Config(app, log_level="info"))
            print(f"MOCK ONLY - {url}", flush=True)
            print("Synthetic results. Temporary database. Ctrl+C to stop.", flush=True)

            if not args.no_browser:
                def open_when_ready() -> None:
                    for _ in range(150):
                        if server.started:
                            webbrowser.open(url)
                            return
                        if server.should_exit:
                            return
                        time.sleep(0.1)

                threading.Thread(target=open_when_ready, daemon=True).start()
            try:
                server.run(sockets=[sock])
            except KeyboardInterrupt:
                pass
            finally:
                db.get_engine().dispose()


if __name__ == "__main__":
    main()
