"""桌面壳测试：用假 webview 模块验证本地服务生命周期与缺失依赖提示。"""

import sys
import types

import pytest

from ai_stocks.desktop import launch_desktop


def test_desktop_requires_pywebview(monkeypatch):
    monkeypatch.setitem(sys.modules, "webview", None)
    with pytest.raises(RuntimeError, match="pip install pywebview"):
        launch_desktop()


def test_desktop_starts_local_server_and_closes_it(monkeypatch, tmp_path):
    calls = []
    fake = types.ModuleType("webview")

    def create_window(title, url, width=None, height=None):
        calls.append(("window", title, url, width, height))

    def start():
        calls.append(("start",))

    fake.create_window = create_window
    fake.start = start
    monkeypatch.setitem(sys.modules, "webview", fake)

    assert launch_desktop(host="127.0.0.1", port=0, data_dir=tmp_path, synthetic=True) == 0
    assert calls[0][0] == "window" and calls[0][2].startswith("http://127.0.0.1:")
    assert calls[0][3] == 1280 and calls[0][4] == 860
    assert calls[1] == ("start",)
