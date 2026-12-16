"""One training epoch: plain float32 cross-entropy over the producer's batches.

Each step is waited for (`synchronize`) before the next batch is taken. MPS runs asynchronously;
without the wait, batches would pile up in memory, and the time the device stands idle could not be
told from the time it works. With it, everything outside a step is the device waiting for data.
"""

import time
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import nn

from hft.datasets.windows import Batch


@dataclass
class EpochStats:
    samples: int = 0
    steps: int = 0
    loss: float = 0.0  # the mean cross-entropy per sample, while the weights were changing
    step_s: float = 0.0  # from a batch in memory to the updated weights
    elapsed_s: float = 0.0

    @property
    def idle_share(self) -> float:
        return 1 - self.step_s / self.elapsed_s if self.elapsed_s else 0.0


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def train_epoch(
    net: nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: Iterable[Batch],
    device: torch.device,
) -> EpochStats:
    net.train()
    out, total = EpochStats(), torch.zeros((), device=device)
    started = time.perf_counter()
    for batch in batches:
        t = time.perf_counter()
        level = torch.from_numpy(batch.level).to(device)
        aux = torch.from_numpy(batch.aux).to(device)
        y = torch.from_numpy(batch.y).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(net(level, aux), y)
        loss.backward()
        optimizer.step()
        total += loss.detach() * len(batch.y)
        synchronize(device)
        out.step_s += time.perf_counter() - t
        out.samples += len(batch.y)
        out.steps += 1
    out.elapsed_s = time.perf_counter() - started
    if not out.samples:
        raise ValueError("the epoch has no batch")
    out.loss = float(total) / out.samples
    if not out.loss == out.loss or out.loss in (float("inf"), float("-inf")):
        raise FloatingPointError(f"the training loss is {out.loss}")
    return out
