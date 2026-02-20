import torch
import torch.nn as nn

class FluxLSTM_597keV(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(FluxLSTM_597keV, self).__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            bias=True
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 432),
            nn.BatchNorm1d(432),
            nn.ReLU(),
            nn.Dropout(p=0.011),

            nn.Linear(432, 114),
            nn.BatchNorm1d(114),
            nn.ReLU(),
            nn.Dropout(p=0.092),

            nn.Linear(114, 93),
            nn.BatchNorm1d(93),
            nn.ReLU(),

            nn.Linear(93, 12),
            nn.BatchNorm1d(12),
            nn.ReLU(),

            nn.Linear(12, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out.squeeze(-1)