"""Encode 17 short waveform patches, then decode each sample separately."""

from torch import Tensor, nn


class PatchLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(11, 16, bidirectional=True, batch_first=True)
        self.decoder = nn.Sequential(
            nn.Flatten(), nn.Linear(17 * 32, 8),
            nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 187),
        )

    def forward(self, x: Tensor) -> Tensor:
        sequence, _ = self.encoder(x.reshape(-1, 17, 11))
        return self.decoder(sequence).unsqueeze(-1)
