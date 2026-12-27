# AiStock

基于 PyTorch 的 A 股 K 线/价格深度学习研究与预测工具：支持 K 线图像 CNN 分类、多步收盘价预测、价格回归与买卖点分类，提供单只股票与指数成分股批量入口。

## 安装

```bash
pip install ai_stocks
# 如需最新 master 的 CLI（PyPI 仅在 v* tag 发布）：
pip install "git+https://github.com/sjzsdu/AiStock.git"
```

## 命令行（CLI）

安装后提供 `ai-stocks` 命令，按「先训练落盘 → 再加载模型评估/预测」的流程使用：

```bash
# 1) 训练并保存 checkpoint（默认留出 20% 测试集，按时间切分 + purge gap）
ai-stocks train --symbol 601688 --data-dir ./data --epochs 20

# 2) 加载同一 checkpoint 在留出测试集上评估（不重新训练）
ai-stocks evaluate --symbol 601688 --data-dir ./data

# 3) 加载同一 checkpoint，用最新窗口预测未来 horizon 个交易日收盘价（不重新训练）
ai-stocks predict --symbol 601688 --data-dir ./data
```

常用选项：
- `--device auto|cpu|cuda|mps`、`--seed`、`--sequence-length`、`--horizon`、`--test-ratio`、`--purge-gap`、`--batch-size`、`--data-dir`、`--checkpoint <path>`。
- `train` 再次运行会**续训**已有 checkpoint；若要从头训练，删除旧 checkpoint 或用 `--checkpoint` 指定新路径。
- `evaluate` / `predict` 必须与 `train` 使用相同的 loader 配置才能命中同一 checkpoint；也可用 `train` 输出的 `checkpoint=` 路径配合 `--checkpoint` 直接指定。
- `train --fit-all` 用全部数据训练（不留测试集，无法诚实评估），之后可用 `predict --fit-all --checkpoint <path>` 预测。
- `--synthetic` 使用确定性合成行情（无需外网数据），便于离线冒烟：`ai-stocks train --synthetic --data-dir ./data --epochs 2 && ai-stocks predict --synthetic --data-dir ./data`。
- `ai-stocks eval` 是一键可复现的离线评估（合成数据：训练 → 评估 → 预测），适合快速验证环境，不是实盘模型训练入口。

### 横截面池化模型（推荐用于选股）

全市场股票共享**一个模型**，按全局交易日期对齐、使用无量纲相对特征，输出可直接横向比较的截面分位打分：

```bash
# 1) 训练一个共享模型，评估留出测试集 MSE 与截面 Rank IC
ai-stocks panel-train --symbols 601688,000001,600519 --data-dir ./data --epochs 10

# 2) 加载同一 checkpoint 评估（不重训）
ai-stocks panel-evaluate --symbols 601688,000001,600519 --data-dir ./data

# 3) 加载同一 checkpoint，输出最新一日全股票打分排序
ai-stocks panel-predict --symbols 601688,000001,600519 --data-dir ./data --top-k 10

# 离线冒烟（无需外网行情，20 只合成股票 400 个交易日）
ai-stocks panel-train --synthetic --data-dir ./data --epochs 5
ai-stocks panel-predict --synthetic --data-dir ./data --top-k 5
```

特征（9 维，均只用 t 及之前的数据）：日收益率、振幅、量比（成交量/20 日均量）、20 日波动率、5/20 日均线偏离、当日收益的截面分位、基准日收益、相对基准超额收益。标签为 `t → t+horizon` 相对沪深 300 超额收益的当日全市场截面分位（0~1）。训练/测试按**全局日期**切分并留出 `purge_gap`，标准化只用测试起点之前的特征拟合。

### KLineFM PIT 数据层

`ai_stocks.klinefm` 提供 PIT 无穿越日线数据层：全市场含退市股 schema、交易日切分 + embargo、
120 根 K 线 → 10 维窗口内相对特征、1/5/20 日超额收益/最大回撤/未来波动率多任务标签、
训练集拟合后冻结的方向分档阈值，以及 `leakage_audit`（任一失败阻断训练）。

```bash
# 离线合成行情输出各切分样本量与标签分布统计（JSON）
ai-stocks klinefm-stats --synthetic
python -m ai_stocks.klinefm --synthetic
# 使用本地 PIT daily_bars CSV
ai-stocks klinefm-stats --bars ./daily_bars.csv
```

```python
from ai_stocks.klinefm import DataConfig, build_klinefm_datasets, KLineWindowDataset

result = build_klinefm_datasets(bars, DataConfig())
X, y, meta = result["datasets"]["train"]
dataset = KLineWindowDataset(X, y, result["label_spec"])
stats = result["stats"]
```

## 快速开始

单只股票（默认挂载 `stock` 预测器，输出未来 5 个交易日收盘价）：

```python
from ai_stocks import StockInfo

s = StockInfo('601688')
s.train()
predicted_prices = s.predict_next_day()  # 首个预测日的还原价格
print(predicted_prices)
```

沪深 300 成分股 K 线涨跌分类（支持 `cuda` / `mps` / `cpu`）：

```python
from ai_stocks import KlinePredictor

kp = KlinePredictor(index='000300', device='mps')
kp.train()
kp.evaluate()
kp.predict()
```

批量多步收盘价预测：

```python
from ai_stocks import StockPredictor

sp = StockPredictor(symbols=['601688', '000001'])
sp.train()
sp.predict_all()
sp.show_predicts(percent=5)
```

## 架构

依赖方向单一，禁止下层反向导入包根：

```
handlers/    单股行情清洗、因果买卖点标注、训练区间归一化
    ↓
datas/       单股序列构造 + 横截面面板（build_panel / PanelDataloader）、全局时间切分与 purge gap
    ↓
moduls/      纯 nn.Module（LSTMModule / PriceModule / OperateModule / KlineModule）
    ↓
predictions/ 统一训练/评估/预测模板、按 symbol 或 pooled+配置隔离的原子 checkpoint
    ↓
predictors/  StockInfo / BaseStocks / StockPredictor / KlinePredictor / CrossSectionPrediction / ai-stocks CLI
```

两条并行链路：
- **单股链路**（`StockHandler` → `StockDataloader` → `StockPrediction`）：一个股一个模型，适合单股研究；
- **横截面链路**（`panel_data` → `build_panel` → `PanelDataloader` → `CrossSectionPrediction`）：全市场共享一个模型，适合选股打分，输出可横向排序。

数据正确性约定：
- 标签只依赖 `t` 时刻及之前的数据：峰谷买卖点由 trailing window 因果判定，无未来函数；
- 归一化统计量只由 Dataloader 训练边界（特征与标签实际用到的行）拟合；训练集与测试集按时间切分，`purge_gap` 默认 `sequence_length + horizon - 1`，保证最后训练标签行严格早于首个测试特征行；
- 检查点按 `symbol + 配置哈希` 隔离，支持 `map_location` 跨设备加载与原子写入；
- 可通过 `data_dir=` 指定数据与 checkpoint 根目录，`set_seed()` 固定随机种子。

## 可复现离线评估

无需外部行情，使用确定性合成数据并固定随机种子，依次执行训练 → `evaluate()` → 预测：

```bash
python -m ai_stocks.offline_eval
python -m ai_stocks.offline_eval --seed 42 --epochs 2 --data-dir ./data
```

输出含义：`final_train_loss` 为最后一个 epoch 的训练 MSE，`test_mse` 为按时间切分并留出 `purge_gap` 后的测试集 MSE，`predicted_prices` 为还原到真实价格区间的未来 3 个预测收盘价。相同参数与环境下重复执行结果一致；不传 `--data-dir` 时 checkpoint 写入临时目录。

## 测试

```bash
pip install pytest numpy pandas scipy torch
pytest
```

`tests/` 全部离线运行，注入合成行情与模型加载器，不依赖外网数据源；包含离线评估入口的可复现性测试。

## KLineFM PIT 日线数据源与回补

`ai_stocks/klinefm/data.py` 定义 `daily_bars` schema 与 `leakage_audit`；`klinefm_sources.py` 提供只读 TongStock SQLite 适配器；`klinefm_backfill.py` 提供全市场回补入口。

```python
from ai_stocks.klinefm import DataConfig, leakage_audit
from klinefm_sources import load_daily_bars

bars = load_daily_bars("tongstock_sqlite", start="2025-12-01", end="2025-12-31",
                       aux_dir="./klinefm_cache")
assert all(leakage_audit(bars, DataConfig()).values())
print(bars.attrs["source_report"])
```

回补（断点续传；失败写入 `blockers.json`，不伪造数据）：

```bash
python -m klinefm_backfill backfill --aux-dir ./klinefm_cache --steps bench,delist,tdx_probe
python -m klinefm_backfill backfill --aux-dir ./klinefm_cache --steps factors --symbols 600519 000001
python -m klinefm_backfill report --aux-dir ./klinefm_cache --output ./klinefm_cache/coverage_report.json
```

口径：TongStock `kline` 的 volume（手）与 amount（百元）统一 ×100 转为股/元；`adj_factor` 为 PIT 累计后复权因子（仅用已公告且除权日 <= t 的事件）；静态 `stockinfo.industry` 不作为 PIT 行业使用。SQLite 只读打开，不会修改原库。

## 免责声明

本项目仅用于量化研究，预测结果不构成投资建议；模型输出不保证收益，实盘前请独立完成样本外验证与风险评估。

## 贡献与许可证

欢迎 Fork 后提交 PR。本项目采用 MIT 许可证，详见 [LICENSE](LICENSE)。

有问题请联系: 122828837@qq.com
