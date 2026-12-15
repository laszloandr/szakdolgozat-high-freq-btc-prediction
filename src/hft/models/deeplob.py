"""DeepLOB (Zhang, Zohren and Roberts 2019) as decided in ADR 0002 A15, with the auxiliary input.

    level [B, W, 40] -> three blocks, each a spatial convolution over the price levels
                        (1x2 stride 2, 1x2 stride 2, 1x10) and two temporal 4x1 convolutions
                     -> Inception, three branches of 32 -> [B, W, 96]
                     -> with aux [B, W, K] beside it -> LSTM (64) -> last step -> 3 logits

Every convolution keeps the time length: the 4x1 kernels are padded with one row before and two
after ("same"), inside the window only, so nothing after the decision point enters. Any `W` works.
The architecture is fixed for every experiment, so its sizes are constants here, not configuration.
"""

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hft.config import LabelsConfig
from hft.datasets.producer import ProducerStats, produce
from hft.datasets.windows import WindowDataset
from hft.models.base import DataSpec, Forecast, log_softmax

FILTERS, BRANCH, HIDDEN, CLASSES = 16, 32, 64, 3
SLOPE = 0.01


def _act() -> nn.Module:
    return nn.LeakyReLU(SLOPE, inplace=True)


def _block(channels: int, width: int, stride: int) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Conv2d(channels, FILTERS, (1, width), (1, stride)), _act()]
    for _ in range(2):
        layers += [nn.ZeroPad2d((0, 0, 1, 2)), nn.Conv2d(FILTERS, FILTERS, (4, 1)), _act()]
    return nn.Sequential(*layers)


class LevelStack(nn.Module):
    """The convolution blocks and the Inception module: [B, W, 4 * depth] -> [B, W, 96]."""

    def __init__(self, depth: int = 10) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [_block(1, 2, 2), _block(FILTERS, 2, 2), _block(FILTERS, depth, 1)]
        )
        self.short = nn.Sequential(
            nn.Conv1d(FILTERS, BRANCH, 1), _act(), nn.Conv1d(BRANCH, BRANCH, 3, padding=1), _act()
        )
        self.long = nn.Sequential(
            nn.Conv1d(FILTERS, BRANCH, 1), _act(), nn.Conv1d(BRANCH, BRANCH, 5, padding=2), _act()
        )
        self.pool = nn.Sequential(
            nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(FILTERS, BRANCH, 1), _act()
        )

    def forward(self, level: torch.Tensor) -> torch.Tensor:
        x = level.unsqueeze(1)
        for block in self.blocks:
            x = block(x)
        x = x.squeeze(-1)
        return torch.cat((self.short(x), self.long(x), self.pool(x)), dim=1).transpose(1, 2)


class DeepLOB(nn.Module):
    def __init__(self, depth: int = 10, aux: int = 0) -> None:
        super().__init__()
        self.depth, self.aux = depth, aux
        self.stack = LevelStack(depth)
        self.lstm = nn.LSTM(3 * BRANCH + aux, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, CLASSES)
        self._compiled: tuple[Callable[[torch.Tensor], torch.Tensor], int] | None = None

    def use_compiled(self, fn: Callable[[torch.Tensor], torch.Tensor], batch_size: int) -> None:
        """Run the level stack through `fn` (`torch.compile(net.stack)`) for batches of exactly
        `batch_size`. A chunk's last, shorter batch takes the plain stack: compiling a graph for
        every such size would cost more than it saves."""
        self._compiled = (fn, batch_size)

    def forward(self, level: torch.Tensor, aux: torch.Tensor | None = None) -> torch.Tensor:
        if self._compiled is not None and len(level) == self._compiled[1]:
            z = self._compiled[0](level)
        else:
            z = self.stack(level)
        if self.aux:
            z = torch.cat((z, aux), dim=2)  # row j of both blocks is the same grid point
        return self.head(self.lstm(z)[0][:, -1])


class DeepLOBForecaster:
    """A trained network with the data it was trained on."""

    def __init__(
        self,
        net: DeepLOB,
        spec: DataSpec,
        device: torch.device,
        *,
        batch_size: int,
        threads: int = 0,
        queue_depth: int = 1,
    ) -> None:
        self.net, self.spec, self.device = net.to(device), spec, device
        self.batch_size, self.threads, self.queue_depth = batch_size, threads, queue_depth

    def predict(self, ds: WindowDataset, day_idx: np.ndarray, rows: np.ndarray) -> Forecast:
        """The forecast at the given points, which must be in time order."""
        self.spec.check(ds)
        out = np.empty((len(rows), CLASSES), np.float32)
        ts = np.empty(len(rows), np.int64)
        was_training = self.net.training
        self.net.eval()
        at = 0
        try:
            with torch.no_grad():
                for batch in produce(
                    ds,
                    ds.consecutive_chunks((day_idx, rows)),
                    self.batch_size,
                    threads=self.threads,
                    queue_depth=self.queue_depth,
                    stats=ProducerStats(),
                ):
                    level = torch.from_numpy(batch.level).to(self.device)
                    aux = torch.from_numpy(batch.aux).to(self.device) if self.net.aux else None
                    out[at : at + len(batch.y)] = self.net(level, aux).cpu().numpy()
                    ts[at : at + len(batch.y)] = batch.ts
                    at += len(batch.y)
        finally:
            self.net.train(was_training)
        if not np.isfinite(out).all():
            raise FloatingPointError("the network returned a non-finite value")
        return Forecast(
            pred=out.argmax(axis=1).astype(np.int8), log_proba=log_softmax(out), logits=out, ts=ts
        )


def save_deeplob(path: Path, net: DeepLOB, spec: DataSpec, labels: LabelsConfig) -> None:
    """The weights with the data and the labels they were trained on (D16)."""
    torch.save(
        {
            "state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "spec": asdict(spec),
            "labels": labels.model_dump(),
        },
        path,
    )


def load_deeplob(path: Path) -> tuple[DeepLOB, DataSpec, LabelsConfig]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    spec = DataSpec.from_dict(data["spec"])
    net = DeepLOB(spec.depth, aux=len(spec.aux))
    net.load_state_dict(data["state"])
    return net, spec, LabelsConfig.model_validate(data["labels"])
