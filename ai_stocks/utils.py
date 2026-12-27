import hashlib

def generate_short_md5(input_string, len = 8):
    md5_hash = hashlib.md5()
    md5_hash.update(input_string.encode('utf-8'))
    return md5_hash.hexdigest()[:len]

def is_a_share(stock_code):
    """
    判断给定的股票代码是否是A股代码且不含字母。

    Args:
    stock_code (str): 股票代码

    Returns:
    bool: 如果是A股代码且不含字母则返回True，否则返回False
    """
    # 检查股票代码长度是否为6位，且全部由数字组成
    if len(stock_code) == 6 and stock_code.isdigit():
        # 检查股票代码是否以0, 3, 6开头
        if stock_code.startswith(("0", "3", "6")):
            return True
    return False


def daily_limit_ratio(symbol):
    """A 股单日涨跌幅限制（不含 ST 的 5% 特殊规则，可用 limit_ratio 覆盖）。"""
    code = str(symbol).zfill(6)
    if code.startswith(("300", "301", "688", "689")):
        return 0.20
    return 0.10


def gpu_info():
    import torch
    # 获取可用的 GPU 数量
    gpu_count = torch.cuda.device_count()
    print(f"Available GPUs: {gpu_count}")

    # 列出每个 GPU 的名称
    for i in range(gpu_count):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")


def compute_split_plan(n_rows, sequence_length, horizon, test_ratio, purge_gap=None):
    """按时间顺序计算训练/测试边界（半开行区间），供 Handler 与 Dataloader 共用。

    样本 i 的特征覆盖 [i, i + sequence_length)，标签最远到 i + sequence_length + horizon - 1。
    要求最后训练标签行 < 首个测试特征起点 split，即 purge_gap >= sequence_length + horizon - 1。
    train_data_end 是训练样本特征与标签实际用到的最后一行 + 1，也是归一化拟合边界。
    """
    min_purge_gap = sequence_length + horizon - 1
    fit_all = test_ratio == 0
    gap = 0 if fit_all else (min_purge_gap if purge_gap is None else purge_gap)
    if not fit_all and gap < min_purge_gap:
        raise ValueError(
            f"purge_gap={gap} is too small: need >= sequence_length + horizon - 1 = {min_purge_gap} "
            "so the last training label precedes the first test feature window"
        )
    n_seq = n_rows - sequence_length - horizon + 1
    if n_seq < 1 or (not fit_all and n_seq < 2):
        raise ValueError(
            f"data too short: {n_rows} rows for sequence_length={sequence_length}, horizon={horizon}"
        )
    n_test = 0 if fit_all else min(max(1, int(n_seq * test_ratio)), n_seq - 1)
    split = n_seq - n_test
    train_end = split - gap
    if train_end <= 0:
        raise ValueError("not enough samples for train/test split with purge_gap")
    return {
        "n_seq": n_seq,
        "n_test": n_test,
        "split": split,
        "train_end": train_end,
        "train_data_end": train_end + sequence_length + horizon - 1,
        "purge_gap": gap,
    }


def set_seed(seed=42):
    """固定随机种子以便实验复现。"""
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
