"""The `feature_report` stage: evidence for decision 21 and the σ floors (ADR 0002 A8, B9).

Two parts, kept apart (.claude/rules/data-separation.md):

- **descriptive**, over the full period, from the per-day diagnostics, one row per partition
  (warm-up, train, embargo, val, test) and publication regime: message rate, usable share, gaps and
  the median `book_age_ms`. It documents the data and informs no modelling choice;
- **modelling evidence**, from warm-up and train days only:
  - per statistic, the distribution of the single-day σ and of the 5-day rolling σ (the σ a floor
    is compared with), with the lowest days, and the shift and σ ratio of each train day under its
    own causal z-score;
  - in total and, if a publication switch is configured, per regime; the switch day itself mixes
    both regimes and is in the total only;
  - the mean `update_count` and `top10_changes`;
  - each train day's median `book_age_ms`, which shows Bybit's push phase;
  - for `net_ofi_deep` (ADR 0002 C3): its correlation with `net_ofi`; the share of its absolute
    sum that falls in grid intervals with a best-price move, an upper bound on the re-indexing
    effect of A19, since such moves coincide with heavy deep flow and an interval sum can cancel;
    and, per message, the share of `|OFI_deep|` carried by messages that moved a best price, the
    only messages on which re-indexing can occur.

  The stage fails if this part reads a day after the end of train.

Output: `report.json` and `report.md` in the stage's cache directory.
"""

import json
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from hft.config import FeatureReportConfig, FeaturesConfig, SplitsConfig
from hft.datasets.splits import Split, days, split_of
from hft.features.normalize import STAT_KEYS, Moments, stats_for
from hft.features.stage import feature_days
from hft.runner import Stage, StageContext
from hft.runner.record import write_json

QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95)
LOWEST = 5


class LeakError(RuntimeError):
    """The modelling part of the report read a day that is not warm-up or train."""


def groups(switch: date | None) -> tuple[str, ...]:
    """The groups of days a report shows: the total and, if the rate switched, each regime."""
    return ("all",) if switch is None else ("all", "200ms", "100ms")


def regime(day: date, switch: date | None) -> str:
    if switch is None:
        return "all"
    if day == switch:
        return "switch"
    return "100ms" if day > switch else "200ms"


def summary(values: list[float], days_: list[date]) -> dict[str, Any] | None:
    """Quantiles and the lowest days of a per-day series."""
    if not values:
        return None
    x = np.array(values)
    out: dict[str, Any] = {
        f"q{round(p * 100):02d}": float(v)
        for p, v in zip(QUANTILES, np.quantile(x, QUANTILES), strict=True)
    }
    order = np.argsort(x)[:LOWEST]
    out["lowest"] = [[f"{days_[i]:%Y-%m-%d}", float(x[i])] for i in order]
    out["days"] = len(values)
    return out


def _median_of(diag: dict[str, Any], name: str) -> float | None:
    return diag[name]["median"] if diag.get(name) else None


def _deep_ofi(parts: list[dict[str, float] | None]) -> dict[str, float | None]:
    """Pooled ADR 0002 C3 evidence from the per-day sums of `deep_ofi_sums`."""
    keys = (
        "n",
        "sx",
        "sy",
        "sxx",
        "syy",
        "sxy",
        "abs_y",
        "abs_y_moved",
        "moved",
        "abs_msg",
        "abs_msg_moved",
    )
    t = {k: sum(p[k] for p in parts if p) for k in keys}
    n = t["n"]
    var_x = n * t["sxx"] - t["sx"] ** 2
    var_y = n * t["syy"] - t["sy"] ** 2
    corr = (
        (n * t["sxy"] - t["sx"] * t["sy"]) / np.sqrt(var_x * var_y) if var_x * var_y > 0 else None
    )
    return {
        "corr_with_net_ofi": None if corr is None else float(corr),
        "abs_share_in_top_move_intervals": t["abs_y_moved"] / t["abs_y"] if t["abs_y"] else None,
        "top_move_interval_share": t["moved"] / n if n else None,
        "msg_abs_share_on_top_moves": t["abs_msg_moved"] / t["abs_msg"] if t["abs_msg"] else None,
    }


def descriptive(
    diag_of: Callable[[date], dict[str, Any]],
    all_days: list[date],
    splits: SplitsConfig,
    switch: date | None,
) -> list[dict[str, Any]]:
    by_part: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in all_days:
        part = split_of(splits, d)
        key = (part.value if part else "embargo", regime(d, switch))
        by_part.setdefault(key, []).append(diag_of(d))
    rows = []
    for (part, reg), diags in by_part.items():
        rates = [g["messages_per_s"] for g in diags if g["messages_per_s"] is not None]
        ages = [a for g in diags if (a := _median_of(g, "book_age_ms")) is not None]
        rows.append(
            {
                "partition": part,
                "regime": reg,
                "days": len(diags),
                "messages_per_s_mean": float(np.mean(rates)) if rates else None,
                "usable_share": sum(g["usable_points"] for g in diags)
                / sum(g["grid_points"] for g in diags),
                "gaps": sum(g["gaps"] for g in diags),
                "book_age_ms_median": float(np.median(ages)) if ages else None,
            }
        )
    return rows


def modelling(
    stats_of: Callable[[date], dict[str, Moments]],
    diag_of: Callable[[date], dict[str, Any]],
    train_days: list[date],
    switch: date | None,
    k: int,
) -> dict[str, Any]:
    by_day: dict[date, dict[str, Moments]] = {}
    for d in train_days:
        for back in range(k, -1, -1):
            day = d - timedelta(days=back)
            if day not in by_day:
                by_day[day] = stats_of(day)
    rolling = {d: stats_for(d, by_day, k) for d in train_days}
    diags = {d: diag_of(d) for d in train_days}

    out: dict[str, Any] = {}
    for group in groups(switch):
        sel = [d for d in train_days if group == "all" or regime(d, switch) == group]
        stats: dict[str, Any] = {}
        for key in STAT_KEYS:
            daily = [by_day[d][key].std for d in sel]
            roll = [rolling[d][key].std for d in sel]
            ok = [d for d in sel if rolling[d][key].std > 0]
            shift = [(by_day[d][key].mean - rolling[d][key].mean) / rolling[d][key].std for d in ok]
            ratio = [by_day[d][key].std / rolling[d][key].std for d in ok]
            stats[key] = {
                "daily_sigma": summary(daily, sel),
                "rolling_sigma": summary(roll, sel),
                "normalised_mean_shift": summary(shift, ok),
                "normalised_sigma_ratio": summary(ratio, ok),
            }
        means = {
            name: [diags[d][name]["mean"] for d in sel if diags[d].get(name)]
            for name in ("update_count", "top10_changes")
        }
        out[group] = {
            "days": len(sel),
            "statistics": stats,
            **{f"{name}_mean": float(np.mean(v)) if v else None for name, v in means.items()},
            "net_ofi_deep": _deep_ofi([diags[d].get("deep_ofi_sums") for d in sel]),
        }
    out["book_age_ms_median_by_day"] = {
        f"{d:%Y-%m-%d}": _median_of(diags[d], "book_age_ms") for d in train_days
    }
    out["days_read"] = sorted(f"{d:%Y-%m-%d}" for d in by_day)
    return out


def _fmt(x: float | None) -> str:
    return "—" if x is None else f"{x:.6g}"


def markdown(rep: dict[str, Any]) -> str:
    shown = [g for g in ("all", "200ms", "100ms") if g in rep["modelling"]]
    lines = ["# Feature report", ""]
    if rep["regime_switch"]:
        lines += [f"Publication switch: {rep['regime_switch']}", ""]
    lines += ["## Descriptive (full period; informs no modelling choice)", ""]
    lines += [
        "| partition | regime | days | messages/s | usable share | gaps | book age median (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rep["descriptive"]:
        lines.append(
            f"| {r['partition']} | {r['regime']} | {r['days']} | {_fmt(r['messages_per_s_mean'])} "
            f"| {r['usable_share']:.4f} | {r['gaps']} | {_fmt(r['book_age_ms_median'])} |"
        )
    m = rep["modelling"]
    lines += ["", "## Modelling evidence (warm-up and train days only)", ""]
    lines += [
        "| group | statistic | daily σ median | rolling σ min | q01 | q05 | median | lowest day |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for group in shown:
        for key, v in m[group]["statistics"].items():
            ds, rs = v["daily_sigma"], v["rolling_sigma"]
            if not rs:
                continue
            lines.append(
                f"| {group} | {key} | {_fmt(ds['q50'])} | {_fmt(rs['q00'])} | {_fmt(rs['q01'])} "
                f"| {_fmt(rs['q05'])} | {_fmt(rs['q50'])} | {rs['lowest'][0][0]} |"
            )
    lines += ["", "| group | days | update_count mean | top10_changes mean |", "|---|---|---|---|"]
    for group in shown:
        g = m[group]
        lines.append(
            f"| {group} | {g['days']} | {_fmt(g['update_count_mean'])} "
            f"| {_fmt(g['top10_changes_mean'])} |"
        )
    lines += [
        "",
        "`net_ofi_deep` (ADR 0002 C3): correlation with `net_ofi`; share of its absolute sum in "
        "intervals with a best-price move (an upper bound on re-indexing); share of such "
        "intervals; per message, share of |OFI_deep| on messages that moved a best price.",
        "",
        "| group | corr with net_ofi | \\|deep\\| share in move intervals | move interval share "
        "| per-message share on moves |",
        "|---|---|---|---|---|",
    ]
    for group in shown:
        d = m[group]["net_ofi_deep"]
        lines.append(
            f"| {group} | {_fmt(d['corr_with_net_ofi'])} "
            f"| {_fmt(d['abs_share_in_top_move_intervals'])} "
            f"| {_fmt(d['top_move_interval_share'])} "
            f"| {_fmt(d['msg_abs_share_on_top_moves'])} |"
        )
    ages = [a for a in m["book_age_ms_median_by_day"].values() if a is not None]
    if ages:
        values, counts = np.unique(ages, return_counts=True)
        common = sorted(zip(counts, values, strict=True), reverse=True)[:5]
        lines += [
            "",
            "Median `book_age_ms` per train day (Bybit's push phase): most frequent values "
            + ", ".join(f"{v:g} ms ({c} days)" for c, v in common),
        ]
    return "\n".join(lines) + "\n"


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def run(ctx: StageContext) -> None:
    f: FeaturesConfig = ctx.config["features"]  # type: ignore[assignment]
    s: SplitsConfig = ctx.config["splits"]  # type: ignore[assignment]
    r: FeatureReportConfig = ctx.config["feature_report"]  # type: ignore[assignment]
    cache = ctx.inputs["features"]
    train_end = s.train[1]

    def guarded(d: date) -> None:
        if d > train_end:
            raise LeakError(f"the modelling evidence read {d}, after the end of train {train_end}")

    def stats_of(d: date) -> dict[str, Moments]:
        guarded(d)
        raw = _read(cache / "stats" / f"{d:%Y-%m-%d}.json")
        return {k: Moments.from_dict(v) for k, v in raw.items()}

    def train_diag(d: date) -> dict[str, Any]:
        guarded(d)
        return _read(cache / "diag" / f"{d:%Y-%m-%d}.json")

    def any_diag(d: date) -> dict[str, Any]:
        return _read(cache / "diag" / f"{d:%Y-%m-%d}.json")

    rep = {
        "regime_switch": r.regime_switch and f"{r.regime_switch:%Y-%m-%d}",
        "descriptive": descriptive(any_diag, feature_days(f), s, r.regime_switch),
        "modelling": modelling(
            stats_of, train_diag, days(s, Split.TRAIN), r.regime_switch, f.norm_days
        ),
    }
    write_json(ctx.output_dir / "report.json", rep)
    (ctx.output_dir / "report.md").write_text(markdown(rep))


FEATURE_REPORT = Stage(
    "feature_report",
    run,
    config_sections=("features", "splits", "feature_report"),
    inputs=("features",),
    code=(
        "hft.features.report",
        "hft.features.stage",
        "hft.features.normalize",
        "hft.features.represent",
        "hft.datasets.splits",
    ),
)
