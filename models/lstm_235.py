import torch
import torch.nn as nn

class FluxLSTM_235keV(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super(FluxLSTM_235keV, self).__init__()
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers, 
            batch_first=True,
            bias=True
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 412),
            nn.BatchNorm1d(412),
            nn.ReLU(),
            nn.Dropout(p=0.368),

            nn.Linear(412, 105),
            nn.BatchNorm1d(105),
            nn.ReLU(),
            nn.Dropout(p=0.091),

            nn.Linear(105, 116),
            nn.BatchNorm1d(116),
            nn.ReLU(),

            nn.Linear(116, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Linear(128, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out.squeeze(-1)