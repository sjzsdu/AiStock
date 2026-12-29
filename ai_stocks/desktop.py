"""桌面壳：用 pywebview 承载同一个本地 Web 页面（可选依赖，需 pip install pywebview）。"""

import threading
from pathlib import Path

from ai_stocks.config import DEFAULT_DATA_DIR


def launch_desktop(host="127.0.0.1", port=0, data_dir=DEFAULT_DATA_DIR, synthetic=False,
                   seed=42, device="auto", title="AiStock 工作台", width=1280, height=860):
    try:
        import webview
    except ImportError as exc:
        raise RuntimeError(
            "桌面模式需要 pywebview，请先安装：pip install pywebview；"
            "或直接使用 `ai-stocks web` 在浏览器访问"
        ) from exc

    from ai_stocks.web import create_server
    server = create_server(host=host, port=port, data_dir=Path(data_dir),
                           synthetic=synthetic, seed=seed, device=device)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://{host}:{server.server_port}"
    try:
        webview.create_window(title, url, width=width, height=height)
        webview.start()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    return 0
