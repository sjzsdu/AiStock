"""本地 Web 工作台：仅依赖标准库，复用 services 层，默认只监听 127.0.0.1。"""

import json
import queue
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ai_stocks import services
from ai_stocks.config import DEFAULT_DATA_DIR

STATIC_DIR = Path(__file__).parent / "static"
SYMBOL_RE = re.compile(r"^[0-9A-Za-z.\-]{1,12}$")
MAX_BODY_BYTES = 64 * 1024


def _json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def _run_action(action, options, config):
    symbol = options["symbol"]
    epochs = options["epochs"]
    if action == "predict":
        return services.predict(symbol, config, auto_train=options.get("auto_train", False), epochs=epochs)
    if action == "train":
        price = services.train(symbol, config, epochs=epochs)
        direction = services.train_direction(symbol, config, epochs=epochs)
        prediction = services.predict(symbol, config, auto_train=False, epochs=epochs)
        return {"price_train": price, "direction_train": direction, **prediction}
    if action == "evaluate":
        price = services.evaluate(symbol, config)
        try:
            direction = services.evaluate_direction(symbol, config)
        except services.CheckpointMissingError as exc:
            direction = {"error": str(exc)}
        return {"price": price, "direction": direction}
    if action == "watchlist":
        rows = []
        for sym in options["symbols"]:
            try:
                rows.append(services.predict(sym, config, auto_train=False, epochs=epochs))
            except services.CheckpointMissingError as exc:
                rows.append({"symbol": sym, "error": str(exc)})
        return {"items": rows}
    if action == "walkforward":
        return services.walkforward(
            config, symbols=options.get("symbols"), synthetic=options.get("synthetic", False),
            compare=options.get("compare", True), epochs=epochs,
            folds=options.get("folds", 3), top_k=options.get("top_k", 5),
        )
    if action == "single_walkforward":
        return services.single_walkforward(
            symbol, config, epochs=options.get("epochs", 30),
            folds=options.get("folds"), include_torch=True,
        )
    raise ValueError(f"未知 action: {action}")


class TaskManager:
    """单工作线程串行执行训练/预测，避免并发写 checkpoint 与 torch 后端竞争。"""

    def __init__(self, config):
        self.config = config
        self._queue = queue.Queue()
        self._tasks = {}
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def submit(self, action, options):
        task_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._tasks[task_id] = {
                "task_id": task_id, "status": "queued", "action": action,
                "symbol": options["symbol"],
            }
        self._queue.put((task_id, action, options))
        return self._tasks[task_id]

    def get(self, task_id):
        with self._lock:
            return dict(self._tasks.get(task_id, {}))

    def _loop(self):
        while True:
            task_id, action, options = self._queue.get()
            with self._lock:
                self._tasks[task_id]["status"] = "running"
            try:
                result = _run_action(action, options, self.config)
                with self._lock:
                    self._tasks[task_id].update(status="done", result=_json_safe(result))
            except Exception as exc:
                with self._lock:
                    self._tasks[task_id].update(status="error", error=f"{type(exc).__name__}: {exc}")
            finally:
                self._queue.task_done()


def make_handler(manager, config):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[web] {self.address_string()} {fmt % args}")

        def _send_json(self, payload, status=200):
            body = json.dumps(_json_safe(payload), ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, path):
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _query_symbol(self):
            qs = parse_qs(urlparse(self.path).query)
            symbol = (qs.get("symbol") or ["601688"])[0].strip()
            if not SYMBOL_RE.match(symbol):
                raise ValueError("股票代码不合法")
            return symbol

        def do_GET(self):
            parsed = urlparse(self.path)
            try:
                if parsed.path in ("/", "/index.html"):
                    return self._send_html(STATIC_DIR / "index.html")
                if parsed.path == "/api/config":
                    return self._send_json({"data_dir": str(config.data_dir), "synthetic": config.synthetic})
                if parsed.path == "/api/models":
                    return self._send_json(services.list_models(config.data_dir))
                if parsed.path == "/api/predict":
                    return self._send_json(services.predict(self._query_symbol(), config))
                if parsed.path == "/api/history":
                    qs = parse_qs(parsed.query)
                    limit = int((qs.get("limit") or ["60"])[0])
                    if not 5 <= limit <= 500:
                        raise ValueError("limit 须在 5~500 之间")
                    return self._send_json(services.history(self._query_symbol(), config, limit=limit))
                if parsed.path.startswith("/api/tasks/"):
                    task_id = parsed.path.rsplit("/", 1)[-1]
                    task = manager.get(task_id)
                    return self._send_json(task, status=404 if not task else 200)
                return self._send_json({"error": "not found"}, status=404)
            except services.CheckpointMissingError as exc:
                return self._send_json({"error": str(exc)}, status=404)
            except ValueError as exc:
                return self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                return self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=500)

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/api/tasks":
                return self._send_json({"error": "not found"}, status=404)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_BODY_BYTES:
                    return self._send_json({"error": "请求体为空或过大"}, status=400)
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                action = payload.get("action", "predict")
                if action not in ("predict", "train", "evaluate", "watchlist", "walkforward",
                                  "single_walkforward"):
                    return self._send_json({"error": f"未知 action: {action}"}, status=400)
                symbol = str(payload.get("symbol", "601688")).strip()
                if not SYMBOL_RE.match(symbol):
                    return self._send_json({"error": "股票代码不合法"}, status=400)
                epochs = int(payload.get("epochs", 10))
                if not 1 <= epochs <= 100:
                    return self._send_json({"error": "epochs 须在 1~100 之间"}, status=400)
                symbols = payload.get("symbols")
                if symbols is not None:
                    if not isinstance(symbols, list) or len(symbols) > 30:
                        return self._send_json({"error": "symbols 须为不超过 30 项的列表"}, status=400)
                    symbols = [str(s).strip() for s in symbols]
                    if not all(SYMBOL_RE.match(s) for s in symbols):
                        return self._send_json({"error": "股票代码不合法"}, status=400)
                options = {
                    "symbol": symbol, "epochs": epochs, "symbols": symbols,
                    "auto_train": bool(payload.get("auto_train", False)),
                    "synthetic": bool(payload.get("synthetic", config.synthetic)),
                    "compare": bool(payload.get("compare", True)),
                    "folds": max(1, min(10, int(payload.get("folds", 3)))),
                    "top_k": max(1, min(20, int(payload.get("top_k", 5)))),
                }
                return self._send_json(manager.submit(action, options), status=202)
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                return self._send_json({"error": f"请求参数错误: {exc}"}, status=400)

    return Handler


def create_server(host="127.0.0.1", port=8000, data_dir=DEFAULT_DATA_DIR, synthetic=False,
                  seed=42, device="auto"):
    """创建本地 Web 服务（不启动），供测试或嵌入使用。"""
    config = services.ServiceConfig(
        data_dir=Path(data_dir), synthetic=synthetic, seed=seed, device=device,
    )
    manager = TaskManager(config)
    return ThreadingHTTPServer((host, port), make_handler(manager, config))


def serve(host="127.0.0.1", port=8000, data_dir=DEFAULT_DATA_DIR, synthetic=False,
          seed=42, device="auto"):
    server = create_server(host=host, port=port, data_dir=data_dir, synthetic=synthetic,
                           seed=seed, device=device)
    print(f"AiStock 本地工作台: http://{host}:{server.server_port}  (Ctrl+C 退出)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
