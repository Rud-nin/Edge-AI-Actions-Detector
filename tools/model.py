"""CNN-LSTM fall detector from docs/plan.md (21,434 parameters)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

WINDOW_SAMPLES = 200
NUM_FEATURES = 4  # ax, ay, az, RMS
PARAMETER_COUNT = 21_434


class LSTM(nn.Module):
    """LSTM with a single combined gate bias, matching the paper's parameter count.

    ``nn.LSTM`` keeps separate ``bias_ih``/``bias_hh`` tensors and would add 192
    parameters over the 21,434 contract.
    """

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.weight_ih = nn.Parameter(torch.empty(4 * hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.empty(4 * hidden_size, hidden_size))
        self.bias = nn.Parameter(torch.empty(4 * hidden_size))
        bound = 1 / hidden_size**0.5
        nn.init.uniform_(self.weight_ih, -bound, bound)
        nn.init.uniform_(self.weight_hh, -bound, bound)
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, return_sequences: bool = False) -> torch.Tensor:
        h = x.new_zeros(x.size(0), self.hidden_size)
        c = x.new_zeros(x.size(0), self.hidden_size)
        gates_x = F.linear(x, self.weight_ih, self.bias)  # (B, T, 4H)
        outputs = []
        for t in range(x.size(1)):
            i, f, g, o = (gates_x[:, t] + F.linear(h, self.weight_hh)).chunk(4, dim=1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            if return_sequences:
                outputs.append(h)
        return torch.stack(outputs, dim=1) if return_sequences else h


class FallCNNLSTM(nn.Module):
    """Four 1-D conv branches -> Conv2d -> reshape -> LSTM-32 (sequence) -> LSTM-16 -> Dense 64/8/2.

    Input is ``(batch, WINDOW_SAMPLES, NUM_FEATURES)``. ``forward`` returns logits;
    apply softmax only when reporting probabilities.
    """

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        # One independent branch per input channel, as in the paper.
        self.branch_convs = nn.ModuleList(
            nn.Conv2d(1, 16, kernel_size=(33, 1), stride=(7, 1)) for _ in range(NUM_FEATURES)
        )
        self.conv2 = nn.Conv2d(16, 32, kernel_size=(4, 3))
        self.lstm1 = LSTM(32, 32)
        self.lstm2 = LSTM(32, 16)
        self.fc1 = nn.Linear(16, 64)
        self.fc2 = nn.Linear(64, 8)
        self.fc3 = nn.Linear(8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or tuple(x.shape[1:]) != (WINDOW_SAMPLES, NUM_FEATURES):
            raise ValueError(
                f"expected input (batch, {WINDOW_SAMPLES}, {NUM_FEATURES}), got {tuple(x.shape)}"
            )
        x = x.unsqueeze(1)  # (B, 1, 200, 4)
        x = torch.cat(
            [conv(x[:, :, :, i : i + 1]) for i, conv in enumerate(self.branch_convs)], dim=3
        )  # (B, 16, 24, 4)
        x = torch.relu(self.conv2(x))  # (B, 32, 21, 2)
        x = x.permute(0, 2, 3, 1).flatten(1, 2)  # (B, 42, 32)
        x = self.lstm1(x, return_sequences=True)  # (B, 42, 32)
        x = self.lstm2(x)  # (B, 16)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)
