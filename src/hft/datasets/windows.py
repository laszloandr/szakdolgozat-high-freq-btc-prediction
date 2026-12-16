"""The windowed dataset: the only way models see data (phase 5; D1, D3, D4, D14; ADR 0005).

Replaces the original `gpu_loaders.py`. Nothing of its logic is kept except the idea of index-based
windows with a stride: it loaded every file onto the GPU, built labels from z-scores in half
precision,
split by fraction and sampled validation at random (D2, D4, D14, D15).

**Decision points.** On each day of a split, row `j` of the feature cache is a valid decision point
if its history `j-h+1 … j` lies in one continuous run of one block (>= 0) and `y[j] != -1`, which
already keeps the horizon inside that block and the day. The history is the rows the window spans,
or longer when `history_rows` says so (ADR 0006 A2). The row before the history is read too, for
`mid_return`; the edge rule puts it in the same block (decision 22). With `labelled=False` (never
for training) the points without a label count as well, as a live system would meet them (D20);
their `y` is -1.

**Window.** The `W` rows `j, j-s, j-2s, …` in time order, `s` = `row_step` (1 unless set): the book
as it stood at those moments, not an average.

**Sampling** (decision 19, ADR 0003 A3, ADR 0005 A2).
- `eval_points`: every valid point, in time order (val, test, the backtest); with a `stride` only
  the grid positions since midnight divisible by it (measurements and early epochs, never a final
  metric). `consecutive_chunks` cuts them into chunks of neighbouring days for `load_chunk`.
- `train_points(epoch)`: the points whose grid position since midnight is `offset(epoch)` modulo
  `train_stride`. The offsets of each cycle of `train_stride` epochs are a permutation drawn from
  (run seed, cycle), so a cycle uses every valid point exactly once. With `shuffle` the order is
  one global shuffle from (run seed, epoch); training does not use it (ADR 0005 A8), the
  data-path measurement of A6 does.
- `train_chunks(epoch)`: the training order (decision 29 as amended, ADR 0005 A8). The train days
  are permuted from (run seed, epoch) and split into ceil(n / `train_chunk_days`) chunks as evenly
  as possible; each chunk holds the epoch's points of its days (the same points as
  `train_points(epoch)`), shuffled from (run seed, epoch, chunk). `load_chunk` reads a chunk's
  days into RAM and `read(..., data=chunk)` serves the batches from there.

**Rows** (decision 23). A grid row's model input depends only on the row, its day's statistics
and, for `mid_return`, the row before it; never on the window, the stride, the batch or the model.
`_normalise_rows` is the one place that turns cache rows into model input: the configured price and
volume representation and auxiliary columns with the same functions that computed the statistics
(`hft.features.represent`), z-scored with that day's statistics from days D-k … D-1
(`hft.features.normalize`): per kind for the level block, per column with its σ floor for the
auxiliary block. Computation is float64; the result is float32.

**Reading.** Every sample keeps its decision time `ts[j]` (D14). Two paths give bitwise the same
samples, both through `_normalise_rows`:
- `read(day_idx, rows)`: from the memmaps, each sample's rows normalised on their own
  (the reference, and the path of the data-path measurement);
- `read(..., data=load_chunk(days))`: `load_chunk` normalises every row of the chunk's days once
  (ADR 0005 A10), then checks the windows over them; a batch only gathers its windows. A row lies
  in about `W` / stride windows of an epoch, so the arithmetic is done once instead of that often.
  A non-finite value inside a valid window fails the load; rows outside every valid window (holes,
  unlabelled ends) are never served.

**States and outcomes** (ADR 0006 B4). `state` gives the raw quantities of a decision point that a
baseline needs and a normalised window no longer holds; it looks back only. `outcome` gives the
realised change over the horizon, for evaluation; nothing that predicts may call it.

The test split is read only with `allow_test=True`, which only `hft eval --final` passes (D4).
"""

import json
from collections.abc import Iterator
from concurrent.futures import Executor
from dataclasses import dataclass, fields
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from hft.config import Config, DatasetConfig
from hft.datasets.npy import read_npy
from hft.datasets.splits import Split, days
from hft.features.normalize import Moments, ZeroSigmaError, stats_for, zscore
from hft.features.represent import STORED_AUX, aux_column, level_block, mid_half_ticks
from hft.labels.forward import forward_change, horizon_steps

_DAY_NS = 86_400_000_000_000


class DatasetError(RuntimeError):
    """The caches cannot serve this dataset (missing, misaligned or inconsistent)."""


@dataclass(frozen=True)
class Batch:
    """A batch of samples. `day` indexes `WindowDataset.days`; `ts` is the decision time (ns)."""

    level: np.ndarray  # float32 [B, W, 4 * depth], layout [ask_p, ask_s, bid_p, bid_s] per level
    aux: np.ndarray  # float32 [B, W, K], the configured auxiliary columns in schema order
    y: np.ndarray  # int64 [B]: DOWN 0, FLAT 1, UP 2; -1 only with `labelled=False`
    ts: np.ndarray  # int64 [B]
    day: np.ndarray  # int32 [B]


Points = tuple[np.ndarray, np.ndarray]  # (day index int32, row int64)


@dataclass(frozen=True)
class PointState:
    """Raw quantities at decision points, from the point and the past only. Mids in half-ticks."""

    ts: np.ndarray  # int64 [n]: the decision time
    mid2: np.ndarray  # int64 [n]
    past_change: np.ndarray  # int64 [n]: mid2 now minus one horizon ago; 0 where it does not exist
    past_mid2: np.ndarray  # int64 [n]: mid2 one horizon ago; 0 where it does not exist
    has_past: np.ndarray  # bool [n]: the past horizon lies in the point's block and day
    obi_l1: np.ndarray  # float64 [n]: level-1 size imbalance, bid minus ask over their sum
    block: np.ndarray  # int32 [n]


@dataclass(frozen=True)
class Outcome:
    """What happened after decision points: for evaluation only."""

    change: np.ndarray  # int64 [n]: mid2 one horizon later minus now; 0 where it does not exist
    exists: np.ndarray  # bool [n]
    y: np.ndarray  # int64 [n]: the label, -1 without one


@dataclass(frozen=True)
class ChunkData:
    """A chunk's days in RAM, every row normalised once (ADR 0005 A8, A10). Read-only: the
    reading threads share it. Day `days[i]` holds rows `start[i] … start[i + 1] - 1`. Everything
    but `valid` is row-level and independent of the window and the sampling; no window is
    materialised."""

    days: np.ndarray  # int64, sorted day indices into WindowDataset.days
    start: np.ndarray  # int64 [len(days) + 1]: the day boundaries
    level: np.ndarray  # float32 [rows, 4 * depth]
    aux: np.ndarray  # float32 [rows, K]
    y: np.ndarray  # the label cache's dtype [rows]
    ts: np.ndarray  # int64 [rows]
    # the sampler's valid decision points (D3) marked on the rows; depends on the window. Held
    # here so that a batch checks its rows with one lookup.
    valid: np.ndarray  # bool [rows]

    @property
    def nbytes(self) -> int:
        return sum(getattr(self, f.name).nbytes for f in fields(self))


@dataclass(frozen=True)
class TrainChunk:
    """One chunk of a training epoch: its days and its points in their shuffled order."""

    days: np.ndarray  # sorted day indices into WindowDataset.days
    day_idx: np.ndarray  # int32 [samples]
    rows: np.ndarray  # int64 [samples]


def chunk_plan(n_days: int, chunk_days: int, seed: int, epoch: int) -> list[np.ndarray]:
    """The epoch's chunks of day indices: a permutation of `0 … n_days-1` from (seed, epoch),
    split into ceil(n_days / chunk_days) chunks as evenly as possible (ADR 0005 A8), each sorted."""
    if n_days < 1 or chunk_days < 1:
        raise ValueError(f"cannot split {n_days} days into chunks of at most {chunk_days}")
    order = np.random.default_rng(np.random.SeedSequence([seed, 4, epoch])).permutation(n_days)
    return [np.sort(c) for c in np.array_split(order, -(-n_days // chunk_days))]


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise DatasetError(f"missing {path}")
    return json.loads(path.read_text())


class WindowDataset:
    """Valid decision points of one split, their sampling, and per-batch reading."""

    def __init__(
        self,
        cfg: Config,
        split: Split,
        *,
        feature_dir: Path,
        label_dir: Path,
        spec: DatasetConfig | None = None,
        allow_test: bool = False,
        labelled: bool = True,
    ) -> None:
        if split is Split.WARMUP:
            raise DatasetError("the warm-up split provides statistics only, never samples")
        if split is Split.TRAIN and not labelled:
            raise DatasetError("training needs labels: labelled=False is for evaluation only")
        for section in ("features", "splits", "labels"):
            if getattr(cfg, section) is None:
                raise DatasetError(f"the {section} section is not set")
        self.days: list[date] = days(cfg.splits, split, allow_test=allow_test)
        spec = spec or cfg.dataset
        if spec is None:
            raise DatasetError("the dataset section is not set")
        self.split = split
        self.spec = spec
        self.labelled = labelled
        self.window = spec.window
        self.row_step = spec.row_step
        self.history = spec.history
        # a window's rows relative to its decision point
        self._offsets = spec.row_step * np.arange(1 - spec.window, 1)
        self.stride = spec.train_stride
        self.chunk_days = spec.train_chunk_days
        self.seed = cfg.run.seed
        self._horizon_s, self._threshold_bps = cfg.labels.horizon_s, cfg.labels.threshold_bps
        self.feature_dir = Path(feature_dir)
        self.label_dir = Path(label_dir)

        meta = _read_json(self.feature_dir / "meta.json")
        self.scale = int(meta["ticks_per_unit"])
        self.grid_ns = int(meta["grid_ms"]) * 1_000_000
        self.depth = int(meta["depth"])
        absent = sorted({f"{d:%Y-%m-%d}" for d in self.days} - set(meta["days"]))
        if absent:
            raise DatasetError(f"the feature cache has no day {', '.join(absent)}")
        needed = {"ts", "block", "price", "size"} | (set(spec.aux) & set(STORED_AUX))
        if missing := needed - set(meta["columns"]):
            raise DatasetError(f"the feature cache lacks the columns {sorted(missing)}")
        self._arrays: dict[int, dict[str, np.ndarray]] = {}
        self._check_labels(meta)
        self._stats = self._load_stats(cfg.features.norm_days)
        self.floor_bound = self._floor_bound()
        self._rows, self._first_pos = self._index()

    # --- construction --------------------------------------------------------------------

    def files(self, k: int) -> dict[str, Path]:
        """The files of day `k` this dataset reads: its cache columns and its labels."""
        day = f"date={self.days[k]:%Y-%m-%d}"
        names = ["ts", "block", "price", "size"] + [c for c in self.spec.aux if c in STORED_AUX]
        paths = {c: self.feature_dir / day / f"{c}.npy" for c in names}
        paths["y"] = self.label_dir / day / "y.npy"
        return paths

    def _day(self, k: int) -> dict[str, np.ndarray]:
        """Day `k`'s cache columns as read-only memmaps, opened once."""
        if k not in self._arrays:
            self._arrays[k] = {c: np.load(p, mmap_mode="r") for c, p in self.files(k).items()}
        return self._arrays[k]

    def _check_labels(self, feature_meta: dict) -> None:
        """D14: the label cache must belong to this feature cache, row by row."""
        stage = _read_json(self.label_dir / "_stage.json")
        if stage.get("inputs", {}).get("features") != self.feature_dir.name:
            raise DatasetError(
                f"the label cache {self.label_dir.name} was built from another feature cache "
                f"({stage.get('inputs', {}).get('features')}), not {self.feature_dir.name}"
            )
        meta = _read_json(self.label_dir / "meta.json")
        if (meta["horizon_s"], meta["threshold_bps"]) != (self._horizon_s, self._threshold_bps):
            raise DatasetError(
                f"the label cache has horizon {meta['horizon_s']} s and threshold "
                f"{meta['threshold_bps']} bps; the config has {self._horizon_s} s and "
                f"{self._threshold_bps} bps"
            )
        if meta["grid_ms"] != feature_meta["grid_ms"]:
            raise DatasetError(
                f"label grid {meta['grid_ms']} ms differs from the feature grid "
                f"{feature_meta['grid_ms']} ms"
            )
        for k, day in enumerate(self.days):
            info = meta["days"].get(f"{day:%Y-%m-%d}")
            arrays = self._day(k)
            ts, y = arrays["ts"], arrays["y"]
            if (
                info is None
                or info["points"] != len(ts)
                or len(y) != len(ts)
                or info["first_ts_ns"] != int(ts[0])
            ):
                raise DatasetError(f"{day}: the label cache is not aligned with the feature cache")

    def _load_stats(self, k: int) -> list[dict[str, Moments]]:
        """Per day of the split, the statistics of days D-k … D-1 (D1)."""
        cache: dict[date, dict[str, Moments]] = {}
        out = []
        for day in self.days:
            for i in range(1, k + 1):
                d = day - timedelta(days=i)
                if d not in cache:
                    path = self.feature_dir / "stats" / f"{d:%Y-%m-%d}.json"
                    if path.is_file():
                        cache[d] = {
                            key: Moments.from_dict(v) for key, v in _read_json(path).items()
                        }
            stats = stats_for(day, cache, k)
            for key in (f"price:{self.spec.price}", f"size:{self.spec.volume}"):
                sigma = stats[key].std
                if not np.isfinite(sigma) or sigma == 0:
                    raise ZeroSigmaError(f"{day}: {key} σ is {sigma} over the previous {k} days")
            for c in self.spec.aux:  # floored when read, but never undefined
                sigma = stats[f"aux:{c}"].std
                if not np.isfinite(sigma):
                    raise DatasetError(f"{day}: aux:{c} σ is {sigma} over the previous {k} days")
            out.append(stats)
        return out

    def _floor_bound(self) -> dict[str, list[str]]:
        """Days of the split on which a configured auxiliary column's σ is below its floor."""
        out = {}
        for day, stats in zip(self.days, self._stats, strict=True):
            bound = [c for c in self.spec.aux if stats[f"aux:{c}"].std < self.spec.sigma_floor[c]]
            if bound:
                out[f"{day:%Y-%m-%d}"] = bound
        return out

    def _index(self) -> tuple[list[np.ndarray], np.ndarray]:
        w = self.history
        rows, first_pos = [], []
        for k in range(len(self.days)):
            arrays = self._day(k)
            block = np.asarray(arrays["block"])
            y = np.asarray(arrays["y"])
            n = len(block)
            # grid position since midnight (UTC) of the day's first point
            first_pos.append(int(arrays["ts"][0]) % _DAY_NS // self.grid_ns)
            if n <= w:
                rows.append(np.empty(0, np.int64))
                continue
            run = np.concatenate(([0], np.cumsum(block[1:] != block[:-1])))
            j = np.arange(w, n)
            ok = (block[j] >= 0) & (run[j - w + 1] == run[j])
            if self.labelled:
                ok &= y[j] != -1
            rows.append(j[ok])
        return rows, np.array(first_pos, np.int64)

    # --- sampling ------------------------------------------------------------------------

    def __len__(self) -> int:
        return int(sum(len(r) for r in self._rows))

    def eval_points(self, stride: int = 1) -> Points:
        """Every valid decision point, in time order (decision 19); with a `stride`, those whose
        grid position since midnight it divides."""
        if stride < 1:
            raise ValueError(f"the evaluation stride must be positive, got {stride}")
        return self._concat(
            [(self._first_pos[k] + r) % stride == 0 for k, r in enumerate(self._rows)]
        )

    def consecutive_chunks(self, points: Points) -> list[TrainChunk]:
        """Points in time order as chunks of at most `train_chunk_days` neighbouring days, the
        order unchanged."""
        d, r = np.asarray(points[0], np.int32), np.asarray(points[1], np.int64)
        if (np.diff(d) < 0).any():
            raise ValueError("the points must be in day order")
        members = np.unique(d)
        if not len(members):
            return []
        out = []
        for days_ in np.array_split(members, -(-len(members) // self.chunk_days)):
            lo, hi = np.searchsorted(d, [days_[0], days_[-1] + 1])
            out.append(TrainChunk(days=days_.astype(np.int64), day_idx=d[lo:hi], rows=r[lo:hi]))
        return out

    def class_counts(self) -> np.ndarray:
        """How many decision points have each class (DOWN, FLAT, UP)."""
        out = np.zeros(3, np.int64)
        for k, r in enumerate(self._rows):
            y = np.asarray(self._day(k)["y"])[r]
            out += np.bincount(y[y >= 0], minlength=3)
        return out

    def train_offset(self, epoch: int) -> int:
        """The epoch's offset: a seeded permutation of `0 … stride-1` per cycle (ADR 0005 A2)."""
        if epoch < 0:
            raise ValueError(f"epoch must be non-negative, got {epoch}")
        cycle, position = divmod(epoch, self.stride)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 0, cycle]))
        return int(rng.permutation(self.stride)[position])

    def _epoch_keep(self, epoch: int) -> list[np.ndarray]:
        """Per day, which valid points the epoch's offset selects."""
        if self.split is not Split.TRAIN:
            raise DatasetError("strided training points exist only on the train split")
        offset = self.train_offset(epoch)
        return [(self._first_pos[k] + r) % self.stride == offset for k, r in enumerate(self._rows)]

    def train_points(self, epoch: int, *, shuffle: bool = True) -> Points:
        """The epoch's training decision points; shuffled from (seed, epoch), or in time order."""
        d, r = self._concat(self._epoch_keep(epoch))
        if shuffle:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, 1, epoch]))
            order = rng.permutation(len(r))
            d, r = d[order], r[order]
        return d, r

    def train_chunks(self, epoch: int) -> list[TrainChunk]:
        """The epoch's training order in chunks of days (ADR 0005 A8)."""
        keep = self._epoch_keep(epoch)
        out = []
        plan = chunk_plan(len(self.days), self.chunk_days, self.seed, epoch)
        for c, members in enumerate(plan):
            ks = members.tolist()
            d = np.concatenate([np.full(int(keep[k].sum()), k, np.int32) for k in ks])
            r = np.concatenate([self._rows[k][keep[k]] for k in ks])
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, 5, epoch, c]))
            order = rng.permutation(len(r))
            out.append(TrainChunk(days=members, day_idx=d[order], rows=r[order]))
        return out

    def _concat(self, keep: list[np.ndarray]) -> Points:
        d = [np.full(int(m.sum()), k, np.int32) for k, m in enumerate(keep)]
        r = [rows[m] for rows, m in zip(self._rows, keep, strict=True)]
        if not d:
            return np.empty(0, np.int32), np.empty(0, np.int64)
        return np.concatenate(d), np.concatenate(r)

    # --- chunk loading and preprocessing (ADR 0005 A8, A10) -------------------------------

    def load_chunk(self, members: np.ndarray, *, pool: Executor | None = None) -> ChunkData:
        """The given days read into RAM past the page cache (A8), in two steps, each one day a job
        (on `pool` when given, every job writing its own rows):
        1. the rows: read, the same length and first `ts` as the files the index was built from,
           normalised once (`_normalise_rows`, A10); nothing here depends on the window or the
           sampling;
        2. the windows over them: the sampler's points still labelled and usable in the loaded
           files, marked in `valid`, and no valid window holding a non-finite value
           (`_check_windows`)."""
        ks = np.unique(np.asarray(members, np.int64))
        if len(ks) and (ks[0] < 0 or ks[-1] >= len(self.days)):
            raise DatasetError(f"a day index lies outside 0 … {len(self.days) - 1}")
        memmaps = [self._day(k) for k in ks.tolist()]  # the files the index was built from
        start = np.zeros(len(ks) + 1, np.int64)
        start[1:] = np.cumsum([len(m["ts"]) for m in memmaps])
        n = int(start[-1])
        y_dtype = memmaps[0]["y"].dtype if memmaps else np.dtype(np.int8)
        out = ChunkData(
            days=ks,
            start=start,
            level=np.empty((n, 4 * self.depth), np.float32),
            aux=np.empty((n, len(self.spec.aux)), np.float32),
            y=np.empty(n, y_dtype),
            ts=np.empty(n, np.int64),
            valid=np.zeros(n, bool),
        )
        usable = np.empty(n, bool)  # block >= 0 per row, for step 2 only

        def rows(i: int) -> None:
            k, lo, hi = int(ks[i]), int(start[i]), int(start[i + 1])
            cols = {c: read_npy(p) for c, p in self.files(k).items()}
            self._check_files(k, cols, memmaps[i]["ts"])
            self._normalise_rows(k, cols, out.level[lo:hi], out.aux[lo:hi])
            out.y[lo:hi] = cols["y"]
            out.ts[lo:hi] = cols["ts"]
            usable[lo:hi] = cols["block"] >= 0

        def windows(i: int) -> None:
            k, lo, hi = int(ks[i]), int(start[i]), int(start[i + 1])
            points = lo + self._rows[k]
            lost = self.labelled and (out.y[points] == -1).any()
            if lost or not usable[points].all():
                raise DatasetError(f"{self.days[k]}: the cache files changed since the index")
            out.valid[points] = True
            self._check_windows(k, out.level[lo:hi], out.aux[lo:hi])

        for step in (rows, windows):
            if pool is None:
                for i in range(len(ks)):
                    step(i)
            else:
                for _ in pool.map(step, range(len(ks))):  # raises the first failure
                    pass
        for f in fields(out):
            getattr(out, f.name).flags.writeable = False
        return out

    def _check_files(self, k: int, cols: dict[str, np.ndarray], ts: np.ndarray) -> None:
        """Day `k`'s loaded files have the length and first `ts` of the memmaps the index was
        built from (the indexed points are checked in step 2 of `load_chunk`)."""
        if any(len(a) != len(ts) for a in cols.values()) or (len(ts) and cols["ts"][0] != ts[0]):
            raise DatasetError(f"{self.days[k]}: the cache files changed since the index")

    def _normalise_rows(
        self, k: int, cols: dict[str, np.ndarray], level: np.ndarray, aux: np.ndarray
    ) -> None:
        """Consecutive cache rows of day `k` as model input, into `level` [n, 4·depth] and `aux`
        [n, K] (float32): the representation and the day's z-score, float64 inside. The one rule
        of both reading paths. Depends on no window, stride, batch or model; a row's
        `mid_return` uses the row before it in `cols`, so the first row's is undefined. Rows in
        holes may be undefined too (0 / 0); no valid window covers them (`_check_windows`, and
        the reference path's own check)."""
        stats, spec = self._stats[k], self.spec
        price, size = stats[f"price:{spec.price}"], stats[f"size:{spec.volume}"]
        with np.errstate(invalid="ignore", divide="ignore"):
            raw = level_block(cols["price"], cols["size"], self.scale, spec.price, spec.volume)
            for c, m in ((slice(0, None, 4), price), (slice(2, None, 4), price)):
                level[:, c] = zscore(raw[:, c], m, level=True)[0]
            for c, m in ((slice(1, None, 4), size), (slice(3, None, 4), size)):
                level[:, c] = zscore(raw[:, c], m, level=True)[0]
            del raw
            for i, c in enumerate(spec.aux):
                x = aux_column(cols, c)
                aux[:, i] = zscore(x, stats[f"aux:{c}"], level=False, floor=spec.sigma_floor[c])[0]

    def _check_windows(self, k: int, level: np.ndarray, aux: np.ndarray) -> None:
        """No history of a valid point of day `k` (rows `j-h+1 … j`, the window's rows among them)
        may hold a non-finite value of the normalised rows."""
        bad = ~(np.isfinite(level).all(axis=1) & np.isfinite(aux).all(axis=1))
        if not bad.any():
            return
        seen = np.zeros(len(bad) + 1, np.int64)
        np.cumsum(bad, out=seen[1:])
        j = self._rows[k]
        if (seen[j + 1] - seen[j + 1 - self.history] > 0).any():
            raise DatasetError(f"{self.days[k]}: a non-finite input value in a valid window")

    # --- reading -------------------------------------------------------------------------

    def read(self, day_idx: np.ndarray, rows: np.ndarray, data: ChunkData | None = None) -> Batch:
        """The samples at the given points, in the given order; from `data` (a loaded chunk) when
        given, else from the memmaps, bitwise the same. Reads no state that changes, so threads
        may share it."""
        day_idx = np.asarray(day_idx, np.int32)
        rows = np.asarray(rows, np.int64)
        if len(day_idx) != len(rows):
            raise DatasetError("day and row arrays differ in length")
        if len(day_idx) and (day_idx.min() < 0 or day_idx.max() >= len(self.days)):
            raise DatasetError(f"a day index lies outside 0 … {len(self.days) - 1}")
        if data is not None:
            return self._gather(day_idx, rows, data)
        b, w, k_aux = len(rows), self.window, len(self.spec.aux)
        level = np.empty((b, w, 4 * self.depth), np.float32)
        aux = np.empty((b, w, k_aux), np.float32)
        y = np.empty(b, np.int64)
        ts = np.empty(b, np.int64)
        for k in np.unique(day_idx).tolist():
            sel = np.flatnonzero(day_idx == k)
            level[sel], aux[sel], y[sel], ts[sel] = self._read_day(k, rows[sel], self._day(k))
        return Batch(level=level, aux=aux, y=y, ts=ts, day=day_idx.copy())  # not a view

    def _gather(self, day_idx: np.ndarray, rows: np.ndarray, data: ChunkData) -> Batch:
        """The samples' windows from a loaded chunk's normalised rows (ADR 0005 A10)."""
        pos = np.searchsorted(data.days, day_idx)
        inside = pos < len(data.days)
        inside[inside] = data.days[pos[inside]] == day_idx[inside]
        if not inside.all():
            raise DatasetError(f"{self.days[day_idx[~inside][0]]} is not in the loaded chunk")
        lo, hi = data.start[pos], data.start[pos + 1]
        g = lo + rows
        ok = (rows >= 0) & (g < hi)
        ok[ok] = data.valid[g[ok]]
        if not ok.all():
            raise DatasetError(
                f"{self.days[day_idx[~ok][0]]}: a requested row is not a valid decision point (D3)"
            )
        window = g[:, None] + self._offsets
        return Batch(
            level=data.level[window],
            aux=data.aux[window],
            y=data.y[g].astype(np.int64),
            ts=data.ts[g],
            day=day_idx.copy(),  # not a view
        )

    def batches(self, points: Points, batch_size: int) -> Iterator[Batch]:
        """Consecutive batches of the given points, in their order."""
        d, r = points
        for start in range(0, len(r), batch_size):
            yield self.read(d[start : start + batch_size], r[start : start + batch_size])

    def _read_day(
        self, k: int, rows: np.ndarray, arrays: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The reference: each sample's rows, and the row before the first, gathered from the
        memmaps and normalised on their own."""
        b, w = len(rows), self.window
        valid = self._rows[k]
        at = np.searchsorted(valid, rows)
        if b and (
            (at >= len(valid)).any() or (valid[np.minimum(at, len(valid) - 1)] != rows).any()
        ):
            raise DatasetError(
                f"{self.days[k]}: a requested row is not a valid decision point (D3)"
            )
        # the window and the row before it
        offsets = (rows[:, None] + np.append(self._offsets[0] - 1, self._offsets)).ravel()
        cache = {c: np.asarray(arrays[c][offsets]) for c in arrays if c not in ("ts", "y")}
        level = np.empty((b * (w + 1), 4 * self.depth), np.float32)
        aux = np.empty((b * (w + 1), len(self.spec.aux)), np.float32)
        self._normalise_rows(k, cache, level, aux)
        # the row before each window only fed mid_return of the window's first row
        level = level.reshape(b, w + 1, -1)[:, 1:]
        aux = aux.reshape(b, w + 1, -1)[:, 1:]

        if not (np.isfinite(level).all() and np.isfinite(aux).all()):
            raise DatasetError(f"{self.days[k]}: a non-finite input value in a valid window")
        return level, aux, np.asarray(arrays["y"][rows], np.int64), np.asarray(arrays["ts"][rows])

    # --- states and outcomes (ADR 0006 B4) ------------------------------------------------

    def _changes(self, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Day `k`'s mid in half-ticks, its change over the next horizon, whether that exists, and
        the horizon in rows."""
        arrays = self._day(k)
        steps = horizon_steps(self._horizon_s, self.grid_ns // 1_000_000)
        mid2 = mid_half_ticks(np.asarray(arrays["price"][:, :2]))
        change, exists = forward_change(mid2, np.asarray(arrays["block"]), steps)
        return mid2, change, exists, steps

    def state(self, day_idx: np.ndarray, rows: np.ndarray) -> PointState:
        """The raw state of decision points; nothing after a point enters."""
        day_idx, rows = np.asarray(day_idx, np.int32), np.asarray(rows, np.int64)
        n = len(rows)
        out = PointState(
            ts=np.zeros(n, np.int64),
            mid2=np.zeros(n, np.int64),
            past_change=np.zeros(n, np.int64),
            past_mid2=np.zeros(n, np.int64),
            has_past=np.zeros(n, bool),
            obi_l1=np.zeros(n),
            block=np.zeros(n, np.int32),
        )
        for k in np.unique(day_idx).tolist():
            sel = np.flatnonzero(day_idx == k)
            j = rows[sel]
            mid2, change, exists, h = self._changes(k)
            # the change from j - h to j is the one that started one horizon ago
            past = np.maximum(j - h, 0)
            has = (j >= h) & exists[past]
            out.ts[sel] = self._day(k)["ts"][j]
            out.mid2[sel] = mid2[j]
            out.has_past[sel] = has
            out.past_change[sel] = np.where(has, change[past], 0)
            out.past_mid2[sel] = np.where(has, mid2[past], 0)
            size = np.asarray(self._day(k)["size"][j, :2], np.float64)
            out.obi_l1[sel] = (size[:, 1] - size[:, 0]) / (size[:, 1] + size[:, 0])
            out.block[sel] = self._day(k)["block"][j]
        return out

    def outcome(self, day_idx: np.ndarray, rows: np.ndarray) -> Outcome:
        """The realised change over the horizon after decision points. Evaluation only."""
        day_idx, rows = np.asarray(day_idx, np.int32), np.asarray(rows, np.int64)
        n = len(rows)
        out = Outcome(
            change=np.zeros(n, np.int64), exists=np.zeros(n, bool), y=np.full(n, -1, np.int64)
        )
        for k in np.unique(day_idx).tolist():
            sel = np.flatnonzero(day_idx == k)
            _, change, exists, _ = self._changes(k)
            out.change[sel], out.exists[sel] = change[rows[sel]], exists[rows[sel]]
            out.y[sel] = self._day(k)["y"][rows[sel]]
        return out
