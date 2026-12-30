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

最简用法（股票代码直接跟在命令后，其余参数均有默认值，checkpoint 默认写 `./data/<symbol>/`）：

```bash
ai-stocks predict 601688          # 真实腾讯行情；输出生产预测、模型对照、次日概率与样本外可信度
ai-stocks train 601688            # 训练并保存 checkpoint（默认留出 20% 测试集 + purge gap）
ai-stocks evaluate 601688         # 加载同一 checkpoint 评估（不重训）
ai-stocks models                  # 列出本地 checkpoint 路径与大小
```

首次使用某只股票、还没有 checkpoint 时：

```bash
ai-stocks predict 601688 --auto-train   # 自动训练价格模型与方向概率模型后再预测
```

传统 `--symbol 601688` 写法仍然兼容。常用选项：
- `--device auto|cpu|cuda|mps`、`--seed`、`--sequence-length`（默认 20，与真实 601688 checkpoint 对齐）、`--horizon`（默认 5）、`--test-ratio`、`--purge-gap`、`--batch-size`、`--data-dir`（默认 `data`）、`--checkpoint <path>`、`--limit-ratio`（单日涨跌幅限制，默认按代码自动判定：主板 10%、创业板/科创板 20%，ST 可用 `--limit-ratio 0.05`）。
- `train` 再次运行会**续训**已有 checkpoint；若要从头训练，删除旧 checkpoint 或用 `--checkpoint` 指定新路径。
- `evaluate` / `predict` 必须与 `train` 使用相同的 loader 配置才能命中同一 checkpoint；也可用 `train` 输出的 `checkpoint=` 路径配合 `--checkpoint` 直接指定。
- `train --fit-all` 用全部数据训练（不留测试集，无法诚实评估），之后可用 `predict --fit-all --checkpoint <path>` 预测。
- `--synthetic` **仅用于离线测试/冒烟**（确定性合成行情，不访问外网）；默认训练、评估、预测、Web 全部使用真实腾讯前复权日 K，不会回退到合成数据。离线冒烟：`ai-stocks train --synthetic --data-dir ./data --epochs 2 && ai-stocks predict --synthetic --data-dir ./data`。
- `ai-stocks eval` 是一键可复现的离线评估（合成数据：训练 → 评估 → 预测），仅用于验证环境与无泄漏，不是实盘模型训练入口。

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

### 概率输出与 walk-forward 验证（准确率评估）

MSE 不能衡量选股胜率。概率模型用 `BCEWithLogitsLoss` 训练、sigmoid 输出「跑赢截面中位数 / 明天上涨」的概率，并给出方向准确率、相对多数类基线的提升、Brier skill、AUC、Rank IC/ICIR 与明确 `verdict`：

```bash
# 滚动扩展窗口样本外评估（每折只用起点前数据训练与标准化，支持 --compare 对比 linear/mlp/lstm）
ai-stocks panel-walkforward --synthetic --compare --folds 4

# 横截面概率模型：训练 → 评估 → 输出概率排序（加 --probability 即可）
ai-stocks panel-train --probability --synthetic --data-dir ./data --epochs 5
ai-stocks panel-evaluate --probability --synthetic --data-dir ./data
ai-stocks panel-predict --probability --synthetic --data-dir ./data --top-k 5

# 单股次日方向概率（601688）
ai-stocks direction-train 601688 --data-dir ./data --epochs 20
ai-stocks direction-evaluate 601688 --data-dir ./data
ai-stocks direction-predict 601688 --data-dir ./data
```

### 单股严格滚动样本外回测（真实行情）

只有约 640 根日 K 时，最容易犯的错误是用训练集/留出集指标冒充预测能力。`single-walkforward` 用扩展窗口逐折重训，每折只用起点前数据拟合标准化与模型，训练/测试之间留 `horizon` 天 purge gap，并同时跑随机游走、历史均值、多数类基线、逻辑回归、HGB 与和生产一致的 LSTM：

```bash
ai-stocks single-walkforward 601688 --data-dir ./data --epochs 40
# 更快：跳过 LSTM，只跑线性/树模型
ai-stocks single-walkforward 601688 --data-dir ./data --no-lstm
```

输出（并缓存到 `data/<symbol>/walkforward.json`）：
- 方向任务：样本外准确率、多数类基线、提升 pp、Brier skill、AUC、单侧 p-value 与 `verdict`；
- 价格任务：未来 horizon 日累计收益还原成价格的 MAE/RMSE，并与随机游走基线做配对检验；
- 选中模型的多头/空仓策略年化夏普、最大回撤、累计收益与买入持有对比；
- 只有方向提升显著且 Brier skill > 0、价格 MAE 显著优于随机游走时，才认为存在可用优势；否则 `verdict=no_edge`，`predict` 的生产预测会退化为随机游走 + 最近 60 日上涨频率，模型输出仅作对照。

`verdict` 判据（全部在样本外计算）：
- `usable_edge`：方向准确率比多数类基线高 ≥2pp、`p ≤ 0.01`、Brier skill > 0、Rank IC > 0、ICIR ≥ 0.3 且 IC t 统计量 ≥ 1.96（单股方向模型不要求 IC）；
- `weak_edge`：提升 ≥1pp、`p ≤ 0.05`、Brier skill > 0、Rank IC > 0、ICIR ≥ 0.2 且 IC t 统计量 ≥ 1.96（单股方向模型不要求 IC）；
- `no_edge`：否则，并列出未达标原因。合成数据仅用于验证流程与无泄漏，不代表真实市场 alpha。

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
## 本地 Web 工作台

零新增依赖（仅 Python 标准库 `http.server`），与 CLI 共用 `ai_stocks/services.py` 服务层，默认只监听 `127.0.0.1`：

```bash
ai-stocks web                              # http://127.0.0.1:8000
ai-stocks web --port 8765 --data-dir ./data
ai-stocks web --synthetic                  # 仅离线测试用的合成行情演示
```

页面以「输入股票代码 → 点『预测』」为唯一主流程：打开即展示默认股票的未来 5 日预测价（明天 / 2 天后…）、最新收盘价、次日上涨概率和大白话结论（含样本外准确率与可信度）；首次查询某只股票会自动训练模型，无需手动点训练。其余功能收在底部「高级功能」折叠区，包含：
- **K 线历史与预测叠加**：最近 N 根日 K（红涨绿跌 + 成交量）与未来 5 日预测价（蓝色），含涨跌停边界表；
- **诚实指标**：次日上涨概率、样本外准确率、多数类基线提升、Brier skill、AUC、p-value 与 verdict；
- **自选股批量预测**：自选代码保存在浏览器本地，一键批量查询已有 checkpoint 并点击行切换股票；
- **单股严格滚动样本外回测**：一键跑随机游走/多数类基线、逻辑回归、HGB 与 LSTM，展示方向准确率、Brier skill、AUC、价格 MAE 与策略夏普；
- **本地模型清单**：checkpoint 路径与大小。

训练/评估/对比任务在后台串行执行并显示状态，不阻塞页面；服务仅限本机使用，请勿对公网暴露。

桌面模式用 `pywebview` 承载同一个本地页面（可选依赖，不随主依赖安装）：

```bash
pip install pywebview
ai-stocks desktop --synthetic        # 打开原生窗口，退出时自动关闭内部服务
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
moduls/      纯 nn.Module（LSTMModule / PriceModule / OperateModule / KlineModule / ClassifierModule）
    ↓
predictions/ 统一训练/评估/预测模板、按 symbol 或 pooled+配置隔离的原子 checkpoint
    ↓
predictors/  StockInfo / BaseStocks / StockPredictor / KlinePredictor / 概率预测器
klinefm/     PIT 无穿越日线数据层、PatchTST 主干与评估框架

services.py  程序化服务层：CLI 与本地 Web 共用的结构化训练/评估/预测入口
web.py       本地 Web 工作台（标准库 HTTP 服务 + 串行任务队列 + static/index.html）
desktop.py   桌面壳（可选 pywebview，复用同一本地页面）
cli.py       ai-stocks 命令入口（含 web / desktop 子命令）

evaluation/  横切评估工具（供 predictions 与 services 调用）：方向准确率、Brier、Rank IC/ICIR、校准分箱、verdict 与 walk-forward
```

两条并行链路：
- **单股链路**（`StockHandler` → `StockDataloader` → `StockPrediction` / `StockDirectionPrediction`）：一个股一个模型，适合单股研究，可输出次日上涨概率；
- **横截面链路**（`panel_data` → `build_panel` → `PanelDataloader` → `CrossSectionPrediction` / `CrossSectionProbabilityPrediction`）：全市场共享一个模型，适合选股打分，输出可横向排序的概率/分位分数。

数据正确性约定：
- 单股 `StockDataloader` 使用无量纲相对特征（日收益、振幅、量比、波动率、均线偏离），标签为**未来逐日收益率**而非绝对价格；`predict` 按涨跌停幅度裁剪逐日收益率后从最新收盘价还原价格，预测不会突破涨停/跌停板；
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

## KLineFM 评估框架与朴素基线（P0）

评估层位于 `ai_stocks/klinefm_eval/`，直接消费生产数据层 `ai_stocks.klinefm.data`（`ai_stocks.klinefm`）产出的 `(X, y, meta, label_spec)` 样本与标签，不重复实现数据/标签逻辑；默认自动发现该模块，`--data-module <path>` 仅用于覆盖外部数据模块路径。`meta` 兼容生产结构化数组（`symbol` / `trade_date`）与 DataFrame/字典，日期缺失或为 `NaT` 时显式报错阻断。

统一口径：
- **信号指标**：逐日截面 Spearman RankIC、ICIR（`mean(IC)/std(IC)`，未年化）、正 IC 占比；按预测分分 `Q` 层后各层 `label` 均值、价差与单调性。
- **组合回测**：信号日 `t` 收盘生成，**T+1 次日开盘成交**；单边成本默认 **10bps**，换手率 `Σ|w_new - w_old|`（双边成交名义/净值）；多头为最高分位等权满仓，多空为最高分位 `+1` / 最低分位 `-1`（总敞口 2）。停牌不交易，涨停不可买、跌停不可卖；停牌/退市当日无行情按最后收盘价估值、收益记 0，无法卖出则冻结持仓至可交易或回测结束；无法成交的仓位维持原权重并受可用资金上限约束。
- **Walk-forward**：每 **6 个月**滚动重训；折内切分满足 `train_end=eval_start 前一日`、`val_end=eval_start`、`test_end=eval_end`，由数据层按 `train_end` 向前留出 embargo 并令 `test` 从 `eval_start` 开始；每折用折前数据（含 embargo）重拟合标签阈值，OOS 预测拼接后统一算指标与回测，测试集不参与调参；无样本的尾部短折记入 `skipped_folds`，不中断整轮评估。
- **基线**：`buy_and_hold`（T+1 等权买入全体可交易股票并持有，不中途调仓；另报告基准指数买入持有）、`momentum_20d`（过去 20 日对数收益）、`reversal_5d`（过去 5 日收益取负）、`moving_average_cross`（MA5/MA20 - 1）。全部只用窗口 `X` 中 `t` 及之前的信息，同分按 symbol 稳定排序，固定 seed 下结果逐字节可复现。
- **指标报告字段**：`rank_ic_mean`、`icir`、`quantile_monotonicity`、`quantile_spread`、`annualized_excess_return`、`max_drawdown`、`turnover`、`long_short_annualized_return` 等，完整定义写入 `report.json` 的 `meta.definitions`。

离线冒烟（确定性合成日线，不依赖外网；约数秒）：

```bash
python -m ai_stocks.klinefm_eval --synthetic \
  --synthetic-symbols 8 --synthetic-days 600 --eval-start 2020-07-01 --eval-end 2020-12-01 \
  --window-len 25 --horizons 5 --n-quantiles 3 --out-dir ./reports/klinefm_eval
```

真实数据（`bars` 字段对齐 `ai_stocks.klinefm.data.BARS_SCHEMA`，支持 CSV/Parquet）：

```bash
python -m ai_stocks.klinefm_eval \
  --bars ./data/klinefm_bars.csv \
  --out-dir ./reports/klinefm_eval --strategies all \
  --cost-bps 10 --retrain-every-months 6 --holding-days 5
```

输出固定为 `report.md`（人读模板：口径 / 分折 / 基线结果表 / 分层收益 / 指标定义）与 `report.json`（机读全量指标，可复现对比）。常用参数：`--eval-start/--eval-end`、`--horizon`、`--n-quantiles`、`--window-len/--horizons/--embargo-days`、`--seed`；`--save-bars` 可导出所用合成日线。不提供投资建议或实盘下单。

直接消费生产数据层输出的 Python 入口：

```python
from ai_stocks.klinefm.data import DataConfig
from ai_stocks.klinefm.synthetic import make_synthetic_bars
from ai_stocks.klinefm_eval import (
    SampleSet, BaselineSignalStrategy, signal_metrics, run_backtest,
    BacktestConfig, load_klinefm_data_module,
)

module = load_klinefm_data_module()  # 自动发现 ai_stocks.klinefm.data
cfg = DataConfig(
    window_len=25, horizons=(5,), embargo_days=21,
    train_end="2019-10-01", val_end="2020-01-01", test_end="2021-01-01",
)
bars = make_synthetic_bars(n_symbols=6, n_days=560, seed=42, start="2019-01-01")
train = SampleSet.from_klinefm_output(module.generate_samples(bars, cfg, "train"), horizons=cfg.horizons)
test = SampleSet.from_klinefm_output(
    module.generate_samples(bars, cfg, "test", label_spec=train.label_spec), horizons=cfg.horizons
)
scores = BaselineSignalStrategy("momentum_20d").fit(train).score(test)
metrics = signal_metrics(test.meta["date"], scores, test.labels_for(5), symbols=test.meta["symbol"])
bt = run_backtest(test.frame(scores, horizon=5)[["date", "symbol", "score"]], bars, BacktestConfig())
```

> 仅用于量化研究，不构成投资建议，不做实盘下单。

## KLineFM P1 单股 PatchTST 主干与三任务头

模型与训练入口位于 `ai_stocks/klinefm_model/`（与数据层 `ai_stocks.klinefm`、评估层 `ai_stocks.klinefm_eval` 分离），对应 `klinefm_architecture.md` v0：

- **主干**：PatchTST 风格单股时序 Transformer——`window_len=120` 切 `patch_len=10`（12 个 patch，10×10→`d_model=192`）+ 可学习位置编码 + 6 层 Pre-LN Transformer（显式多头注意力 + RoPE + GELU + dropout 0.1），池化后输出个股表征 `h(i,t)`。
- **三任务头**：方向分档（3 horizon × 3 档 CrossEntropy）、超额收益回归（3 horizon Huber δ=1.0）、风险预测（`max_dd`/`future_vol` 的点预测 Huber + 0.9 分位 Pinball）。
- **联合损失**：`L_ft = 0.4·L_dir + 0.4·L_excess + 0.2·L_risk`；先冻结主干只训任务头 `head_epochs=2` 个 epoch，再以 `lr_backbone=3e-5` / `lr_head=1e-3` 全参微调；AdamW（weight_decay=0.05）、warmup + cosine、grad_clip=1.0、AMP 自动（CPU 关闭）。
- **早停与选模**：只看验证集 `val_rankic_5d`（patience=4）；测试集仅在配置冻结后 `--eval-test` 评估一次；方向分档阈值来自训练集拟合的 `FittedLabelSpec`，验证/测试不重拟合；`leakage_audit` 任一失败直接抛出 `LeakageAuditError` 阻断训练。
- **评估口径**：模型打分 = 超额收益回归头主 horizon（默认 5 日）输出；与朴素基线共用 `ai_stocks.klinefm_eval` 的逐日 RankIC/ICIR、分层标签指标与 T+1、10bps 回测。
- **接口**：`X (N,L,10)` 窗口内相对特征；`RiskHead` 输出通道顺序 `[max_dd_h1..hH, future_vol_h1..hH]`。配置默认值见 `ai_stocks/klinefm_model/config.py`，YAML 模板见 `configs/v0.yaml`（读取 YAML 需要可选依赖 `pyyaml`，也可用 JSON 配置）。

离线合成闭环冒烟（确定性合成行情，验证「数据 → 训练 → 评估 → 报告」链路，不碰真实数据）：

```bash
python -m ai_stocks.klinefm_model --synthetic \
  --synthetic-symbols 6 --synthetic-days 420 \
  --window-len 30 --horizons 5 --patch-len 5 \
  --d-model 16 --nhead 2 --layers 1 --ffn-ratio 2 \
  --epochs 2 --head-epochs 1 --batch-size 32 --warmup-steps 2 \
  --seeds 42,43 --eval-test --out-dir ./reports/klinefm_model_smoke
```

v0 结构（合成数据，按需缩短 epoch；真实数据 `--bars` 需满足 `ai_stocks.klinefm.data.BARS_SCHEMA` 且 `leakage_audit` 全绿）：

```bash
python -m ai_stocks.klinefm_model --synthetic \
  --config ai_stocks/klinefm_model/configs/v0.yaml \
  --epochs 2 --head-epochs 1 --warmup-steps 10 \
  --seeds 42,43 --save-checkpoints --out-dir ./reports/klinefm_model_v0
```

输出 `report.md`（人读：数据与口径 / 模型与训练配置 / 验证集多 seed 指标与训练曲线 / 基线对比 / 验收对照 / 指标定义与边界说明）、`report.json`（机读全量指标与数据指纹）、`experiment_config.json`（实际生效配置），`--save-checkpoints` 写入 `checkpoints/seed{seed}.pt`（含 `model_config` / `train_config` / `state_dict`）。相同 seed、配置与数据指纹下训练历史、验证指标与权重逐字节一致（`python -m ai_stocks.klinefm_model` 固定 Python/NumPy/PyTorch 种子与 DataLoader 洗牌顺序，数据按 `(symbol, trade_date)` 稳定排序）。

边界说明：本模块当前只验证模型骨架与合成/小样本工程闭环；当前 PIT 复权因子覆盖不足，**不得基于真实全市场数据用其输出收益或选股结论**，真实信号验证待 WAN-496 补齐因子后另开训练任务。P1 不启用横截面注意力、自监督预训练与视觉分支（P2/P3）。

## 测试

```bash
pip install pytest numpy pandas scipy torch
pytest
```

`tests/` 全部离线运行，注入合成行情与模型加载器，不依赖外网数据源；包含离线评估入口的可复现性测试。

## KLineFM PIT 日线数据源与回补

`ai_stocks/klinefm/data.py` 定义 `daily_bars` schema 与 `leakage_audit`；`klinefm_sources.py` 提供只读 TongStock SQLite 适配器与 canonical cache 加载器；`klinefm_backfill.py` 提供全市场回补、抽样核对与导出入口。

### 统一数据路径（canonical source）

- **唯一训练/评估真相源**：回补目录 `klinefm_cache/`（默认 `./klinefm_cache`），包含 `bars/{symbol}.csv` 全市场日线、`adj_factor.csv`（按 symbol 分片 `adj_factor_parts/` 流式合并）PIT 累计复权因子、`bench_close.csv`、`delisted.csv`、`factors_manifest.json` 覆盖清单、`factor_verification.json`、`coverage_report.json`、`blockers.json`。
- **TongStock SQLite 只读原始种子**：仅作为回补时的回退收盘价来源；本机快照只有 27 只代码，不能单独作为全市场训练真相源，也绝不会被写入。
- **评估层与模型层消费同一份 canonical 数据**：先 `export` 出带完整 `BARS_SCHEMA` 的 `daily_bars.csv`（默认剔除 `blocked_symbols`，导出前强制校验 `leakage_audit` 全绿）；评估层 `python -m ai_stocks.klinefm_eval --bars ./klinefm_cache/daily_bars.csv ...` 与模型层 `load_daily_bars("cache", aux_dir="./klinefm_cache")` 读取同一份 bars，不经手两套数据加工。

```python
from ai_stocks.klinefm import DataConfig, leakage_audit
from klinefm_sources import load_daily_bars, filter_trainable_bars, coverage_report

bars = load_daily_bars("cache", start="2025-12-01", end="2025-12-31",
                       aux_dir="./klinefm_cache")
assert all(leakage_audit(bars, DataConfig()).values())
report = coverage_report(bars)
print(report["missing_fields"], report["trainable"], report["blocked_symbols"])
trainable = filter_trainable_bars(bars)  # 剔除 PIT 因子未覆盖/受阻断的标的
```

### 回补、抽样核对与导出

```bash
# 1) 基准指数、退市名单、TDX 探测（失败如实写入 blockers.json，不伪造数据）
python -m klinefm_backfill backfill --aux-dir ./klinefm_cache --steps bench,delist,tdx_probe
# 2) 全市场 PIT 因子 + Sina 日线缓存（自动枚举 stockinfo + delisted；按 symbol 断点续传，可并发）
python -m klinefm_backfill backfill --aux-dir ./klinefm_cache --steps factors --workers 8 --sleep 0.1
# 3) 抽样核对因子跳变与除权除息事件一致（公告日 <= 除权日，跳变比例 = 理论除权比）
python -m klinefm_backfill verify-factors --aux-dir ./klinefm_cache --limit 10
# 4) 覆盖率与降级字段报告（含训练区间 2011-01-01 ~ 2026-01-01 因子覆盖率）
python -m klinefm_backfill report --aux-dir ./klinefm_cache --output ./klinefm_cache/coverage_report.json
# 5) 导出评估层/模型层共用的 daily_bars.csv（窗口按需收窄；默认剔除 blocked_symbols，导出前校验 leakage_audit 全绿）
python -m klinefm_backfill export --aux-dir ./klinefm_cache \
  --output ./klinefm_cache/daily_bars.csv --start 2025-01-01 --end 2025-12-31
```

`--symbols 600519 000001 --force` 可只重跑指定标的；`--limit N` 限制数量；`--factor-start 2010-01-01` 控制因子分片起始日期（空串为全历史）。

### 口径与显式降级字段

- `adj_factor`：PIT 累计后复权因子，事件来自 akshare 分红送转 + 配股（公告日 <= 除权日且除权日 <= t 才生效）；训练区间覆盖不足 100% 时 `provenance.pit_factor_coverage < 1`，`degraded_fields.adj_factor` 标 `partial`/`missing` 并触发 `RuntimeWarning`，缺失标的列入 `blocked_symbols`，`filter_trainable_bars` 可将其剔除出训练。
- `volume`/`amount`：TongStock `kline` 的 volume（手）与 amount（百元）统一 ×100 转为股/元。
- `bench_close`：基准指数收盘 asof 对齐，缺失时标 `partial`/`missing`。
- `delisted_date`：来自交易所退市名单；窗口内不含退市股或 aux 未命中时标 `missing`（幸存者偏差审计将失败）。
- `industry_code`：**missing**。静态 `stockinfo.industry` 不是 PIT，严禁使用；需提供带生效日期的 `industry_pit.csv` 才会启用。
- `is_suspended`：**missing**。当前无历史停牌/ST 状态表（`security_status.csv`），仅对已观测 bar 置 False；TDX xdxr 通道探测不可达。
- `limit_flags`：**derived**。由前收盘价与板块涨跌停规则因果推导，**并非交易所原始标志**，未按历史板块规则日期切换（`degraded_fields.limit_flags` 标 `derived` 并告警）。
- 空窗口（无交易行）返回完整 `BARS_SCHEMA` 空 DataFrame；所有降级均通过 `provenance.degraded_fields` + `RuntimeWarning` 显式暴露，不静默伪装成真实 PIT。`coverage_report` 输出 `missing_fields`/`degraded_fields`/`warnings`/`trainable`/`blocked_symbols`。

## 免责声明

本项目仅用于量化研究，预测结果不构成投资建议；模型输出不保证收益，实盘前请独立完成样本外验证与风险评估。

## 贡献与许可证

欢迎 Fork 后提交 PR。本项目采用 MIT 许可证，详见 [LICENSE](LICENSE)。

有问题请联系: 122828837@qq.com
