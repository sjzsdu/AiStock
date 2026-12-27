"""方向/胜率分类头：输出 logits，配合 BCEWithLogitsLoss 得到可校准概率。"""

import torch.nn as nn


class ClassifierModule(nn.Module):
    def __init__(self, input_size=9, hidden_size=32, output_size=1,
                 head="linear", dropout=0.2, num_layers=1):
        super().__init__()
        if head not in ("linear", "mlp", "lstm"):
            raise ValueError(f"unknown head: {head}")
        self.head = head
        if head == "linear":
            self.net = nn.Linear(input_size, output_size)
        elif head == "mlp":
            self.net = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, output_size),
            )
        else:
            self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                               dropout=(0 if num_layers == 1 else dropout))
            self.net = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        if self.head == "lstm":
            out, _ = self.rnn(x)
            x = out[:, -1, :]
        else:
            x = x[:, -1, :]
        return self.net(x)
