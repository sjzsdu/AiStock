"""本地 Web 工作台与 services 层的端到端测试（合成行情，不访问外网）。"""

import json
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ai_stocks.cli import build_parser
from ai_stocks.web import create_server


def _request(base, path, payload=None):
    url = base + path
    if payload is None:
        req = Request(url)
    else:
        req = Request(url, data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=60) as resp:
            return resp.status, resp.read().decode("utf-8")
    except HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


def _wait_task(base, task_id, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status, body = _request(base, f"/api/tasks/{task_id}")
        assert status == 200
        task = json.loads(body)
        if task["status"] in ("done", "error"):
            return task
        time.sleep(0.1)
    raise AssertionError("task timed out")


def test_web_end_to_end(tmp_path):
    server = create_server(host="127.0.0.1", port=0, data_dir=tmp_path, synthetic=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        status, body = _request(base, "/")
        assert status == 200 and "AiStock 股价预测" in body

        status, body = _request(base, "/api/config")
        assert status == 200 and json.loads(body)["synthetic"] is True

        status, body = _request(base, "/api/predict?symbol=601688")
        assert status == 404 and "checkpoint 不存在" in json.loads(body)["error"]

        status, body = _request(base, "/api/tasks", {"action": "train", "symbol": "601688", "epochs": 1})
        assert status == 202
        task = _wait_task(base, json.loads(body)["task_id"])
        assert task["status"] == "done", task
        assert len(task["result"]["predicted_prices"]) == 5
        assert "up_probability" in task["result"]
        assert task["result"]["direction_verdict"] in ("no_edge", "weak_edge", "usable_edge")
        assert task["result"]["daily_limit_ratio"] == 0.10

        status, body = _request(base, "/api/tasks", {"action": "predict", "symbol": "601688", "epochs": 1})
        assert status == 202
        again = _wait_task(base, json.loads(body)["task_id"])
        assert again["status"] == "done", again
        assert again["result"]["predicted_prices"] == task["result"]["predicted_prices"]

        status, body = _request(base, "/api/tasks", {"action": "evaluate", "symbol": "601688", "epochs": 1})
        assert status == 202
        ev = _wait_task(base, json.loads(body)["task_id"])
        assert ev["status"] == "done" and "test_mse" in ev["result"]["price"]

        status, body = _request(base, "/api/history?symbol=601688&limit=30")
        assert status == 200
        hist = json.loads(body)
        assert len(hist["bars"]) == 30 and hist["daily_limit_ratio"] == 0.10
        assert set(hist["bars"][0]) == {"date", "open", "close", "high", "low", "volume"}

        status, body = _request(base, "/api/tasks", {
            "action": "watchlist", "symbol": "601688",
            "symbols": ["601688", "600000"], "epochs": 1,
        })
        assert status == 202
        wl = _wait_task(base, json.loads(body)["task_id"])
        assert wl["status"] == "done"
        items = {row["symbol"]: row for row in wl["result"]["items"]}
        assert len(items["601688"]["predicted_prices"]) == 5
        assert "error" in items["600000"]

        status, body = _request(base, "/api/models")
        assert status == 200
        models = json.loads(body)
        assert models["count"] == 2 and models["total_kb"] > 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_web_rejects_bad_input(tmp_path):
    server = create_server(host="127.0.0.1", port=0, data_dir=tmp_path, synthetic=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        assert _request(base, "/api/tasks", {"action": "destroy", "symbol": "601688"})[0] == 400
        assert _request(base, "/api/tasks", {"action": "predict", "symbol": "../etc"})[0] == 400
        assert _request(base, "/api/tasks", {"action": "predict", "epochs": 999})[0] == 400
        assert _request(base, "/api/predict?symbol=..%2Fetc")[0] == 400
        assert _request(base, "/api/history?limit=9999")[0] == 400
        assert _request(base, "/api/tasks", {"action": "watchlist", "symbols": ["../etc"]})[0] == 400
        assert _request(base, "/api/tasks/no-such-id")[0] == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_web_predict_auto_train(tmp_path):
    server = create_server(host="127.0.0.1", port=0, data_dir=tmp_path, synthetic=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        status, body = _request(base, "/api/tasks", {
            "action": "predict", "symbol": "601688", "epochs": 1, "auto_train": True,
        })
        assert status == 202
        task = _wait_task(base, json.loads(body)["task_id"])
        assert task["status"] == "done", task
        assert len(task["result"]["predicted_prices"]) == 5
        assert "up_probability" in task["result"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_web_walkforward_compare(tmp_path):
    server = create_server(host="127.0.0.1", port=0, data_dir=tmp_path, synthetic=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        status, body = _request(base, "/api/tasks", {
            "action": "walkforward", "symbol": "601688", "epochs": 2, "folds": 2, "compare": True,
        })
        assert status == 202
        task = _wait_task(base, json.loads(body)["task_id"], timeout=120)
        assert task["status"] == "done", task
        result = task["result"]
        assert set(result["results"]) == {"linear", "mlp", "lstm"}
        assert result["results"]["linear"]["verdict"] in ("no_edge", "weak_edge", "usable_edge")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_cli_exposes_web_and_desktop_subcommands():
    args = build_parser().parse_args(["web", "--port", "8123"])
    assert args.command == "web" and args.port == 8123 and args.host == "127.0.0.1"
    desk = build_parser().parse_args(["desktop", "--width", "1024"])
    assert desk.command == "desktop" and desk.width == 1024 and desk.port == 0
