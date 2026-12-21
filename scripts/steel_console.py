"""Local-only launcher. Open the page after the service is ready."""
import socket
import webbrowser

import uvicorn


if __name__ == "__main__":
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        url = f"http://127.0.0.1:{port}/static/steel.html"

        class LocalServer(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets=sockets)
                if self.started:
                    print(url, flush=True)
                    webbrowser.open(url)

        LocalServer(uvicorn.Config("src.service.main:app", host="127.0.0.1",
                                   port=port)).run(sockets=[listener])
