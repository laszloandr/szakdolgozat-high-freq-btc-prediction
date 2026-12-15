"""One setting of the window pilot in a process of its own, so its memory is its own (ADR 0006).

Run as `python -m hft.train.pilot_worker <request.json> <result.json>`. Three kinds:
- `train`: one variant with one seed, trained for all epochs, its val predictions stored;
- `rehearse`: a few steps of one variant, to time the plan before it starts;
- `baselines`: the four baselines on the val points of the last epoch.

Reads train (samples), warm-up (statistics) and val (predictions, and the cut-offs of
`imbalance_l1`); never the test split.
"""

import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from hft.config import Config, DatasetConfig
from hft.datasets.producer import ProducerStats, produce
from hft.datasets.splits import Split
from hft.datasets.windows import TrainChunk, WindowDataset
from hft.device import get_device
from hft.eval import predictions
from hft.eval.metrics import log_loss
from hft.models.base import DataSpec
from hft.models.baselines import ImbalanceL1, Majority, Persistence, Stratified
from hft.models.deeplob import DeepLOB, DeepLOBForecaster, save_deeplob
from hft.seed import set_seed
from hft.train.loop import synchronize, train_epoch

WARM_STEPS = 5  # the first steps compile the graph; the rehearsal does not time them


def variant_spec(cfg: Config, name: str) -> DatasetConfig:
    """The dataset of one variant: E0, the pilot's common history, stride and chunks."""
    p = cfg.pilot
    v = p.variants[name]
    return DatasetConfig.model_validate(
        cfg.dataset.model_dump()
        | {
            "window": v.window,
            "row_step": v.row_step,
            "history_rows": p.history_rows,
            "train_stride": p.train_stride,
            "train_chunk_days": p.train_chunk_days,
            "price": "raw",
            "volume": "raw",
            "aux": (),
        }
    )


def _seeded(cfg: Config, seed: int) -> Config:
    return cfg.model_copy(update={"run": cfg.run.model_copy(update={"seed": seed})})


def _datasets(cfg: Config, req: dict[str, Any], name: str) -> tuple[WindowDataset, WindowDataset]:
    features, labels = Path(req["feature_dir"]), Path(req["label_dir"])
    spec = variant_spec(cfg, name)
    train = WindowDataset(cfg, Split.TRAIN, feature_dir=features, label_dir=labels, spec=spec)
    # predictions at every point a live system would meet, labelled or not (D20)
    val = WindowDataset(
        cfg, Split.VAL, feature_dir=features, label_dir=labels, spec=spec, labelled=False
    )
    return train, val


def _network(
    cfg: Config, ds: WindowDataset, seed: int
) -> tuple[DeepLOB, torch.optim.Optimizer, DeepLOBForecaster]:
    """The seed's weights are the same for every variant: no layer's shape depends on the window."""
    p = cfg.pilot
    device = get_device(p.device)
    set_seed(seed)
    net = DeepLOB(ds.depth)
    forecaster = DeepLOBForecaster(
        net,
        DataSpec.of(ds),
        device,
        batch_size=p.batch_size,
        threads=ds.spec.threads,
        queue_depth=ds.spec.queue_depth,
    )
    if p.compile:
        net.use_compiled(torch.compile(net.stack), p.batch_size)
    optimizer = torch.optim.AdamW(net.parameters(), lr=p.learning_rate, weight_decay=p.weight_decay)
    return net, optimizer, forecaster


def _device_bytes(device: torch.device) -> int | None:
    return torch.mps.driver_allocated_memory() if device.type == "mps" else None


def _epoch(
    ds: WindowDataset,
    net: DeepLOB,
    optimizer: torch.optim.Optimizer,
    chunks: list[TrainChunk],
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    stats = ProducerStats()
    batches = produce(
        ds,
        chunks,
        batch_size,
        threads=ds.spec.threads,
        queue_depth=ds.spec.queue_depth,
        stats=stats,
    )
    try:
        e = train_epoch(net, optimizer, batches, device)
    finally:
        batches.close()
    return asdict(e) | {
        "idle_share": e.idle_share,
        "load_s": float(sum(stats.load_s)),
        "samples_per_s": e.samples / e.elapsed_s,
        "device_bytes": _device_bytes(device),
    }


def train(cfg: Config, req: dict[str, Any], out: Path) -> dict[str, Any]:
    p, name, seed = cfg.pilot, req["variant"], req["seed"]
    started = time.perf_counter()
    cfg = _seeded(cfg, seed)
    ds, val = _datasets(cfg, req, name)
    net, optimizer, forecaster = _network(cfg, ds, seed)
    device = forecaster.device
    result: dict[str, Any] = {
        "variant": name,
        "seed": seed,
        "spec": asdict(DataSpec.of(ds)),
        "parameters": sum(x.numel() for x in net.parameters()),
        "decision_points": {"train": len(ds), "val": len(val)},
        "floor_bound": ds.floor_bound | val.floor_bound,
        "setup_s": time.perf_counter() - started,
        "epochs": [],
    }
    sparse = val.eval_points(p.val_stride)
    for epoch in range(p.epochs):
        row = {"epoch": epoch} | _epoch(
            ds, net, optimizer, ds.train_chunks(epoch), p.batch_size, device
        )
        last = epoch == p.epochs - 1
        points = val.eval_points(p.final_val_stride) if last else sparse
        t = time.perf_counter()
        frame = predictions.with_forecast(
            predictions.points_frame(val, points), f := forecaster.predict(val, *points)
        )
        row["val_s"] = time.perf_counter() - t
        row["val_points"] = len(frame)
        y = frame["y"].to_numpy()
        row["val_log_loss"] = float(log_loss(y[y >= 0], f.log_proba[y >= 0]).mean())
        predictions.write(
            frame, out / ("predictions.parquet" if last else f"epoch_{epoch}.parquet")
        )
        result["epochs"].append(row)
        print(json.dumps({"variant": name, "seed": seed} | row), flush=True)
    save_deeplob(out / "model.pt", net, DataSpec.of(ds), cfg.labels)
    return result | {"elapsed_s": time.perf_counter() - started}


def rehearse(cfg: Config, req: dict[str, Any], out: Path) -> dict[str, Any]:
    """Time a variant on its first chunk and project its whole run. Nothing is kept."""
    p, name = cfg.pilot, req["variant"]
    started = time.perf_counter()
    ds, val = _datasets(cfg, req, name)
    net, optimizer, forecaster = _network(cfg, ds, p.seeds[0])
    device = forecaster.device
    setup_s = time.perf_counter() - started
    chunks = ds.train_chunks(0)

    def head(c: TrainChunk, batches: int) -> TrainChunk:
        n = batches * p.batch_size
        return replace(c, day_idx=c.day_idx[:n], rows=c.rows[:n])

    t = time.perf_counter()
    _epoch(ds, net, optimizer, [head(chunks[0], WARM_STEPS)], p.batch_size, device)
    warm_s = time.perf_counter() - t
    e = _epoch(ds, net, optimizer, [head(chunks[0], p.rehearsal_steps)], p.batch_size, device)
    train_sps = e["samples"] / (e["elapsed_s"] - e["load_s"])

    dense = val.eval_points(p.final_val_stride)
    n = min(len(dense[1]), p.rehearsal_steps * p.batch_size)
    points = (dense[0][:n], dense[1][:n])
    forecaster.predict(val, *(x[: WARM_STEPS * p.batch_size] for x in points))  # compiles
    t = time.perf_counter()
    forecaster.predict(val, *points)
    val_sps = n / (time.perf_counter() - t)  # its chunk load included: an underestimate

    epoch_points = sum(len(c.rows) for c in chunks)
    sparse_points = len(val.eval_points(p.val_stride)[1])
    train_s = p.epochs * (epoch_points / train_sps + e["load_s"] * len(chunks))
    val_s = ((p.epochs - 1) * sparse_points + len(dense[1])) / val_sps
    synchronize(device)
    return {
        "variant": name,
        "train_samples_per_s": train_sps,
        "val_points_per_s": val_sps,
        "epoch_points": epoch_points,
        "val_points": {"epoch": sparse_points, "last": len(dense[1])},
        "idle_share": e["idle_share"],
        "device_bytes": _device_bytes(device),
        "projected_s_per_seed": setup_s + warm_s + train_s + val_s,
    }


def baselines(cfg: Config, req: dict[str, Any], out: Path) -> dict[str, Any]:
    """The baselines at the decision points of the pilot's last epoch."""
    p = cfg.pilot
    ds, val = _datasets(cfg, req, "A")  # the points are the same for every variant
    counts = ds.class_counts()
    points = val.eval_points(p.final_val_stride)
    state, frame = val.state(*points), predictions.points_frame(val, points)
    y = frame["y"].to_numpy()
    rules = {
        "majority": Majority.fit(counts),
        "stratified": Stratified.fit(counts, cfg.run.seed),
        "persistence": Persistence(cfg.labels.threshold_bps),
        "imbalance_l1": ImbalanceL1.fit(state.obi_l1[y >= 0], y[y >= 0]),
    }
    frame = frame.with_columns(
        *(pl.Series(name, rule.predict(state).pred) for name, rule in rules.items()),
        # how strongly the two rules lean, to compare them at a model's coverage
        score_persistence=state.past_change / np.where(state.has_past, state.past_mid2, 1) * 1e4,
        score_imbalance_l1=state.obi_l1,
    )
    predictions.write(frame, out / "baselines.parquet")
    return {
        "train_class_counts": counts.tolist(),
        "rules": {name: asdict(rule) for name, rule in rules.items()},
        "without_past_return": int(np.sum(~state.has_past)),
        "points": len(frame),
    }


KINDS = {"train": train, "rehearse": rehearse, "baselines": baselines}


def main(argv: list[str]) -> int:
    request, result = Path(argv[0]), Path(argv[1])
    req = json.loads(request.read_text())
    cfg = Config.model_validate(req["config"])
    out = KINDS[req["kind"]](cfg, req, result.parent)
    out["code"] = str(Path(__file__).parents[1])
    result.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
