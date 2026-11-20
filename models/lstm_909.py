import torch
import torch.nn as nn


class FluxLSTM_909keV(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(FluxLSTM_909keV, self).__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            bias=True
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 428),
            nn.BatchNorm1d(428),
            nn.ReLU(),
            nn.Dropout(p=0.382),

            nn.Linear(428, 95),
            nn.BatchNorm1d(95),
            nn.ReLU(),
            nn.Dropout(p=0.075),

            nn.Linear(95, 95),
            nn.BatchNorm1d(95),
            nn.ReLU(),

            nn.Linear(95, 120),
            nn.BatchNorm1d(120),
            nn.ReLU(),

            nn.Linear(120, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out.squeeze(-1)