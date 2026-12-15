"""The pilot's analysis, from stored predictions only (ADR 0006 A6–A9).

`analyse` reads `baselines/` and `settings/*/` of a pilot run and writes `analysis/<key>/` with
`analysis.json`, `report.md` and `evaluation.yaml`. The key covers the `evaluation` section and the
source of `hft.eval`, so another utility matrix, or a correction here, gives a second analysis
beside the first, without a model. Only seeds with all four variants are used.

`D - A` on the log-loss is the pilot's question, fixed before the run. The other pairs and metrics
describe; with that many of them some verdicts arise by chance.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from hft.config import Config, EvaluationConfig, config_hash, to_plain
from hft.eval import clusters, metrics, predictions
from hft.eval.compare import block_interval, contrast
from hft.eval.selective import (
    coverage_curve,
    decide,
    precision_at_count,
    signal_metrics,
    utility_matrix,
)
from hft.labels.forward import DOWN, FLAT, UP
from hft.models.base import log_softmax
from hft.runner import provenance
from hft.runner.record import write_json
from hft.sections.pilot import VARIANTS

QUESTION = "D - A"
INTERACTION = "(C - A) - (D - B)"
RULES = ("persistence", "imbalance_l1")  # the baselines a model has to beat
BASELINES = ("majority", "stratified", "persistence", "imbalance_l1")
CONSISTENCY_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
# first minus second, and the question the pair answers
CONTRASTS = {
    QUESTION: (("D",), ("A",), "5 min at 3 s against 20 s at 200 ms: lookback or resolution"),
    "C - A": (("C",), ("A",), "a longer lookback at 200 ms"),
    "D - B": (("D",), ("B",), "a longer lookback at 3 s"),
    "B - A": (("B",), ("A",), "a coarser resolution at 20 s"),
    "D - C": (("D",), ("C",), "a coarser resolution at 5 min"),
    INTERACTION: (("C", "B"), ("A", "D"), "does the lookback depend on the resolution"),
}
DAILY = {"log_loss": True, "trade_utility": False, "directional_f1": False}  # lower is better?

Daily = dict[int, dict[int, float]]  # seed -> day -> value


def _interval_settings(ev: EvaluationConfig) -> dict[str, Any]:
    c = ev.comparison
    return {
        "block_days": c.block_days,
        "confidence": c.confidence,
        "samples": c.samples,
        "seed": c.seed,
    }


def analysis_key(ev: EvaluationConfig) -> str:
    h = hashlib.sha256(config_hash(to_plain(ev)).encode())
    for path in sorted(Path(__file__).parent.glob("*.py")):
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


def _daily_f1(y: np.ndarray, pred: np.ndarray, day: np.ndarray) -> dict[int, float]:
    return {
        int(d): metrics.scores(metrics.confusion(y[day == d], pred[day == d]))["directional_f1"]
        for d in np.unique(day)
    }


def _trade_values(y: np.ndarray, action: np.ndarray, ev: EvaluationConfig) -> np.ndarray:
    return np.where(action == FLAT, 0.0, utility_matrix(ev.utility)[y, action])


def _spread(values: dict[int, float]) -> dict[str, float]:
    x = np.array(list(values.values()))
    return {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0}


def _shares(y: np.ndarray) -> dict[str, float]:
    return dict(zip(metrics.CLASSES, (np.bincount(y, minlength=3) / len(y)).tolist(), strict=True))


def _points(
    f: pl.DataFrame, pred: np.ndarray, action: np.ndarray, ev: EvaluationConfig
) -> tuple[dict[str, Any], dict[str, dict[int, float]]]:
    """Point metrics of labelled rows, and the daily values the comparisons use."""
    y, day = f["y"].to_numpy().astype(np.int64), f["day"].to_numpy()
    move = predictions.move_bps(f)
    cm = metrics.confusion(y, pred)
    daily = {
        "directional_f1": _daily_f1(y, pred, day),
        "trade_utility": metrics.per_day(_trade_values(y, action, ev), day),
    }
    return {
        "points": len(y),
        "confusion": cm.tolist(),
        "predicted": _shares(pred.astype(np.int64)),
        **metrics.scores(cm),
        "signals": signal_metrics(y, action, move, ev.utility, cost_bps=ev.cost_bps),
        "days_with_signals": len(np.unique(day[action != FLAT])),
    }, daily


def _network(
    frame: pl.DataFrame, rules: pl.DataFrame, ev: EvaluationConfig, spacing_s: float
) -> tuple[dict[str, Any], dict[str, dict[int, float]]]:
    """One trained variant at the dense val points. `rules`: the baselines' scores there."""
    f = frame.filter(pl.col("y") >= 0)
    strength = rules.filter(pl.col("y") >= 0)
    raw = predictions.logits(f)
    lp = log_softmax(raw)
    p = np.exp(lp)
    y, day = f["y"].to_numpy().astype(np.int64), f["day"].to_numpy()
    move = predictions.move_bps(f)
    out, daily = _points(f, raw.argmax(axis=1), decide(p, ev.utility), ev)
    loss = metrics.log_loss(y, lp)
    daily["log_loss"] = metrics.per_day(loss, day)
    moved = y != FLAT
    out["precision_at_equal_coverage"] = {
        name: precision_at_count(strength[f"score_{name}"].to_numpy(), y, out["signals"]["signals"])
        for name in RULES
    }
    out |= {
        "log_loss": float(loss.mean()),
        "auc_move": metrics.auc(p[:, UP] + p[:, DOWN], moved),
        "auc_direction": metrics.auc((raw[:, UP] - raw[:, DOWN])[moved], y[moved] == UP),
        "calibration": {
            name: metrics.calibration(p[:, i], y == i, ev.calibration_bins)
            for i, name in enumerate(metrics.CLASSES)
        },
        "signals_lenient": signal_metrics(
            y, decide(p, ev.utility_lenient), move, ev.utility_lenient, cost_bps=ev.cost_bps
        ),
        "coverage_curve": coverage_curve(
            y, p, move, ev.coverage_levels, ev.utility, cost_bps=ev.cost_bps
        ),
        "clusters": _clusters(frame, ev, spacing_s),
    }
    return out, daily


def _clusters(frame: pl.DataFrame, ev: EvaluationConfig, spacing_s: float) -> dict[str, Any]:
    """Clusters are built from every point, labelled or not, as a live system would (D20)."""
    ts, y = frame["ts"].to_numpy(), frame["y"].to_numpy().astype(np.int64)
    p, move = np.exp(log_softmax(predictions.logits(frame))), predictions.move_bps(frame)
    rule, out = ev.clusters, {}
    for scale in rule.scales_s:
        a = clusters.aggregate(
            ts,
            p[:, UP],
            p[:, DOWN],
            spacing_s=spacing_s,
            scale_s=scale,
            vote_min=rule.vote_min,
        )
        c = clusters.find_clusters(a, rule)
        out[str(scale)] = clusters.cluster_metrics(
            ts,
            a,
            c,
            y,
            move,
            ev.utility,
            cost_bps=ev.cost_bps,
            gap_s=rule.episode_gap_s,
            spacing_s=spacing_s,
        ) | {
            "by_consistency": clusters.precision_by_consistency(a, y, CONSISTENCY_EDGES),
            "null": clusters.shuffled_days_null(
                ts,
                y,
                c,
                ev.utility,
                spacing_s=spacing_s,
                gap_s=rule.episode_gap_s,
                permutations=ev.comparison.permutations,
                seed=ev.comparison.seed,
            ),
        }
    return out


def _curve(where: Path, epochs: int, last: pl.DataFrame, val_stride_ns: int) -> list[float]:
    """The val log-loss after every epoch, on the points all epochs share."""
    out = []
    for e in range(epochs):
        f = last if e == epochs - 1 else pl.read_parquet(where / f"epoch_{e}.parquet")
        f = f.filter((pl.col("y") >= 0) & (pl.col("ts") % val_stride_ns == 0))
        y = f["y"].to_numpy().astype(np.int64)
        out.append(float(metrics.log_loss(y, log_softmax(predictions.logits(f))).mean()))
    return out


def _combine(daily: dict[str, Daily], names: tuple[str, ...]) -> Daily:
    first = daily[names[0]]
    return {s: {d: sum(daily[n][s][d] for n in names) for d in first[s]} for s in first}


def _gate(
    runs: dict[int, dict[str, Any]],
    trade: Daily,
    baselines: dict[str, dict[int, float]],
    ev: EvaluationConfig,
) -> dict[str, Any]:
    """What a variant must reach to be called successful; a model that only says FLAT fails the
    first two."""
    kw = _interval_settings(ev)
    days = sorted(next(iter(trade.values())))
    mean = np.array([np.mean([trade[s][d] for s in trade]) for d in days])
    earned = block_interval(mean, **kw)
    against = {
        name: contrast(
            trade,
            {s: baselines[name] for s in trade},
            lower_is_better=False,
            seed_noise=ev.comparison.seed_noise,
            **kw,
        )
        for name in RULES
    }
    # a rule that never abstains loses on the trade utility to anyone who stays silent, so the
    # signals are also held against as many of the rule's own strongest points
    sharper = all(
        r["signals"]["precision"] is not None
        and other is not None
        and r["signals"]["precision"] > other
        for r in runs.values()
        for other in r["precision_at_equal_coverage"].values()
    )
    primary = str(ev.clusters.primary_scale_s)
    nulls = [r["clusters"][primary]["null"] for r in runs.values()]
    p_values = {m: [n[m]["p_value"] if n else None for n in nulls] for m in ev.gate.null_metrics}
    checks = {
        "signals_earn": earned is not None and earned[0] > 0,
        "enough_signals": all(
            r["signals"]["coverage"] >= ev.gate.min_coverage
            and r["days_with_signals"] >= ev.gate.min_days
            for r in runs.values()
        ),
        "beats_baselines": all(c["verdict"] == "first better" for c in against.values())
        and (sharper or not ev.gate.equal_coverage),
        "clusters_beat_null": all(
            v is not None and v < ev.gate.null_alpha for m in p_values.values() for v in m
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "trade_utility": float(mean.mean()),
        "trade_utility_interval": earned,
        "against_baselines": against,
        "cluster_p_values": p_values,
    }


def analyse(run_dir: Path, cfg: Config) -> Path:
    """Write the analysis of a pilot run; returns its directory."""
    ev = cfg.evaluation
    ran = Config.model_validate(yaml.safe_load((run_dir / "config.yaml").read_text()))
    p, grid_ms = ran.pilot, ran.features.grid_ms
    spacing_s = p.final_val_stride * grid_ms / 1000
    where = {
        s: {v: run_dir / "settings" / f"{s}-{v}" for v in VARIANTS}
        for s in p.seeds
        if all((run_dir / "settings" / f"{s}-{v}" / "result.json").is_file() for v in VARIANTS)
    }
    if not where:
        raise ValueError(f"{run_dir.name} has no seed with all four variants")

    base = pl.read_parquet(run_dir / "baselines" / "baselines.parquet")
    labelled = base.filter(pl.col("y") >= 0)
    y = labelled["y"].to_numpy().astype(np.int64)
    counts = json.loads((run_dir / "baselines" / "result.json").read_text())
    table, base_trade = {}, {}
    for name in BASELINES:
        pred = labelled[name].to_numpy().astype(np.int64)
        table[name], daily = _points(labelled, pred, pred, ev)
        base_trade[name] = daily["trade_utility"]
    prior = np.array(counts["train_class_counts"], float)
    prior_loss = -np.log(prior / prior.sum())[y]
    table["majority"]["log_loss"] = float(prior_loss.mean())
    for name in RULES:
        score = labelled[f"score_{name}"].to_numpy()
        table[name]["precision_by_coverage"] = [
            precision_at_count(score, y, max(1, int(np.ceil(c * len(y)))))
            for c in ev.coverage_levels
        ]

    runs: dict[str, dict[int, dict[str, Any]]] = {v: {} for v in VARIANTS}
    daily: dict[str, dict[str, Daily]] = {m: {v: {} for v in VARIANTS} for m in DAILY}
    for s, dirs in where.items():
        for v, d in dirs.items():
            frame = pl.read_parquet(d / "predictions.parquet")
            if not frame["ts"].equals(base["ts"]) or not frame["y"].equals(base["y"]):
                raise ValueError(f"{d.name}: the variants were not scored on the same points")
            result = json.loads((d / "result.json").read_text())
            out, by_day = _network(frame, base, ev, spacing_s)
            out["val_log_loss_by_epoch"] = _curve(
                d, p.epochs, frame, p.val_stride * grid_ms * 1_000_000
            )
            out["cost"] = _cost(d, result)
            runs[v][s] = out
            for m in DAILY:
                daily[m][v][s] = by_day[m]

    kw = _interval_settings(ev)
    sha, dirty = provenance.git_state(provenance.PROJECT_ROOT)
    analysis = {
        "run_id": run_dir.name,
        "key": analysis_key(ev),
        "analysed_with": {"git_sha": sha, "dirty": dirty},
        "evaluation": to_plain(ev),
        "seeds": sorted(where),
        "primary_metric": "log_loss",
        "truth": {
            "points": len(y),
            "days": int(labelled["day"].n_unique()),
            "shares": _shares(y),
            "always_flat": signal_metrics(
                y, np.full(len(y), FLAT), np.zeros(len(y)), ev.utility, cost_bps=ev.cost_bps
            ),
        },
        "baselines": table,
        "variants": {v: {str(s): r for s, r in runs[v].items()} for v in VARIANTS},
        "daily": {v: {m: _spread(_mean_days(daily[m][v])) for m in DAILY} for v in VARIANTS},
        "contrasts": {
            m: {
                name: {"question": text}
                | contrast(
                    _combine(daily[m], a),
                    _combine(daily[m], b),
                    lower_is_better=lower,
                    seed_noise=ev.comparison.seed_noise,
                    **kw,
                )
                for name, (a, b, text) in CONTRASTS.items()
            }
            for m, lower in DAILY.items()
        },
        "gates": {v: _gate(runs[v], daily["trade_utility"][v], base_trade, ev) for v in VARIANTS},
    }
    out = run_dir / "analysis" / analysis["key"]
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "analysis.json", analysis)
    (out / "evaluation.yaml").write_text(yaml.safe_dump(to_plain(ev), sort_keys=False))
    (out / "report.md").write_text(markdown(analysis, p.variants, grid_ms))
    return out


def _mean_days(d: Daily) -> dict[int, float]:
    days = next(iter(d.values()))
    return {k: float(np.mean([d[s][k] for s in d])) for k in days}


def _cost(where: Path, result: dict[str, Any]) -> dict[str, Any]:
    e = result["epochs"]
    monitor = where / "monitor.json"
    samples = json.loads(monitor.read_text())["samples"] if monitor.is_file() else []
    feet = [x["footprint"] for x in samples if x["footprint"] is not None]
    pressure = [x["pressure"] for x in samples if x["pressure"] is not None]
    device = [x["device_bytes"] for x in e if x["device_bytes"] is not None]
    return {
        "total_s": result["elapsed_s"],
        "train_s": sum(x["elapsed_s"] for x in e),
        "val_s": sum(x["val_s"] for x in e),
        "train_samples_per_s": sum(x["samples"] for x in e) / sum(x["elapsed_s"] for x in e),
        "idle_share": float(np.mean([x["idle_share"] for x in e])),
        "device_bytes_max": max(device, default=None),
        "footprint_bytes_max": max(feet, default=None),
        "pressure_max": max(pressure, default=None),
    }


# --- the report -----------------------------------------------------------------------------------


def _num(x: float | None, digits: int = 3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f} %"


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        *("| " + " | ".join(r) + " |" for r in rows),
        "",
    ]


def markdown(a: dict[str, Any], variants: dict[str, Any], grid_ms: int) -> str:
    def mean(v: str, *path: str, digits: int = 3, show: Any = None) -> str:
        values = []
        for r in a["variants"][v].values():
            for key in path:
                r = r[key]
            values.append(r)
        if any(x is None for x in values):
            return "–"
        return (show or (lambda x: _num(x, digits)))(float(np.mean(values)))

    truth, ev = a["truth"], a["evaluation"]
    scale = str(ev["clusters"]["primary_scale_s"])
    out = [
        f"# Window pilot, run `{a['run_id']}`",
        "",
        f"Val only, {truth['days']} days, {truth['points']:,} labelled points, seeds {a['seeds']}. "
        "The numbers of a variant are means over its seeds. Not a result under "
        "evaluation-protocol.md: short training, sampled val points, one use: choosing the window.",
        "",
        "True classes: " + ", ".join(f"{k} {_pct(x)}" for k, x in truth["shares"].items()) + ".",
        "",
        "## Comparison",
        "",
        f"The question fixed before the run is **{QUESTION} on the log-loss**. Everything else "
        "describes: among this many pairs some verdicts arise by chance.",
        "",
        "Daily paired differences, first minus second. *Over days*: block bootstrap, for these "
        "seeds. *Over seeds*: t-interval of the seeds' means. *Inconclusive* is not evidence of "
        "equality.",
        "",
    ]
    for m, title in (
        ("log_loss", "Log-loss (primary, lower is better)"),
        ("trade_utility", "Trade utility (higher is better)"),
        ("directional_f1", "Directional F1 (higher is better)"),
    ):
        rows = []
        for name, c in a["contrasts"][m].items():
            days, seeds = (
                f"{i[0]:.5f} … {i[1]:.5f}" if i else "–"
                for i in (c["interval"], c["seed_interval"])
            )
            verdict = c["verdict"]
            if name == INTERACTION and verdict != "inconclusive":
                # neither side is a configuration: say which spacing gains more from the lookback
                fine = verdict == "first better"
                verdict = f"the lookback helps more at {'200 ms' if fine else '3 s'}"
            rows.append(
                [
                    name,
                    c["question"],
                    _num(c["difference"], 5),
                    days,
                    seeds,
                    " ".join(f"{x:+.5f}" for x in c["by_seed"].values()),
                    verdict,
                ]
            )
        out += [f"### {title}", ""]
        head = ["Pair", "Question", "Difference", "Over days", "Over seeds", "By seed", "Verdict"]
        out += _table(head, rows)

    out += ["## Point metrics", ""]
    head = ["", "Log-loss", "AUC move", "AUC direction", "Dir. F1", "Macro F1", "MCC"]
    head += ["P/R DOWN", "P/R FLAT", "P/R UP", "Says D / F / U"]
    rows = []
    for v in VARIANTS:
        x = variants[v]
        name = f"**{v}**: {x.window} x {x.row_step * grid_ms / 1000:g} s"
        rows.append(
            [name, mean(v, "log_loss", digits=4), mean(v, "auc_move"), mean(v, "auc_direction")]
            + [mean(v, m) for m in ("directional_f1", "macro_f1", "mcc")]
            + [
                f"{mean(v, 'precision', c, digits=2)} / {mean(v, 'recall', c, digits=2)}"
                for c in metrics.CLASSES
            ]
            + [" / ".join(mean(v, "predicted", c, show=_pct) for c in metrics.CLASSES)]
        )
    for name, b in a["baselines"].items():
        rows.append(
            [name, _num(b.get("log_loss"), 4), "–", "–"]
            + [_num(b[m]) for m in ("directional_f1", "macro_f1", "mcc")]
            + [f"{b['precision'][c]:.2f} / {b['recall'][c]:.2f}" for c in metrics.CLASSES]
            + [" / ".join(_pct(b["predicted"][c]) for c in metrics.CLASSES)]
        )
    out += _table(head, rows)
    out += ["Across days, mean ± standard deviation:", ""]
    rows = [
        [f"**{v}**"]
        + [f"{a['daily'][v][m]['mean']:.4f} ± {a['daily'][v][m]['std']:.4f}" for m in DAILY]
        for v in VARIANTS
    ]
    out += _table(["", "Log-loss", "Trade utility", "Directional F1"], rows)

    out += [
        "## Signals under the asymmetric utility",
        "",
        "Trade utility is 0 for a model that only says FLAT. Net bps: mid to mid minus the fee, "
        "without spread or latency, and neighbouring signals share almost the whole horizon: not "
        "a backtest.",
        "",
    ]
    keys = ("coverage", "precision", "opposite_rate", "hit_rate")
    rows = [
        [f"**{v}**", *(mean(v, "signals", k, show=_pct) for k in keys)]
        + [mean(v, "signals", "trade_utility", digits=5)]
        + [mean(v, "signals", "net_bps_per_signal", digits=1)]
        for v in VARIANTS
    ]
    for name, b in a["baselines"].items():
        s = b["signals"]
        rows.append(
            [name, *(_pct(s[k]) for k in keys)]
            + [_num(s["trade_utility"], 5), _num(s["net_bps_per_signal"], 1)]
        )
    out += _table(
        ["", "Coverage", "Precision", "Opposite", "Hit rate", "Trade utility", "Net bps a signal"],
        rows,
    )

    out += ["### Precision (opposite) of the most confident points", ""]
    levels = ev["coverage_levels"]
    rows = []
    for v in VARIANTS:
        row = [f"**{v}**"]
        for i in range(len(levels)):
            at = [r["coverage_curve"][i] for r in a["variants"][v].values()]
            p, o = (np.mean([x[k] for x in at]) for k in ("precision", "opposite_rate"))
            row.append(f"{_pct(p)} ({_pct(o)})")
        rows.append(row)
    rows += [[n, *(_pct(x) for x in a["baselines"][n]["precision_by_coverage"])] for n in RULES]
    out += _table(["", *(_pct(x) for x in levels)], rows)

    out += [
        "## Directional clusters",
        "",
        "Consistency describes the predictions, precision what happened after the opening. The "
        "null pairs each day's predictions with another day's labels. *Inside* is the precision "
        "over every point a cluster is open. Precision also rewards knowing which days are busy; "
        "the hit rate looks at the direction alone. *Episodes found* needs its own p: a side held "
        "all day finds many by chance.",
        "",
    ]
    rows = []
    for v in VARIANTS:
        for s in ev["clusters"]["scales_s"]:
            c = ("clusters", str(s))
            nulls = [r["clusters"][str(s)]["null"] for r in a["variants"][v].values()]
            p = [
                " ".join(_num(n[m]["p_value"]) if n else "–" for n in nulls)
                for m in ("precision", "hit_rate", "detection")
            ]
            rows.append(
                [
                    f"**{v}**",
                    (f"{s / 60:g} min" if s >= 60 else f"{s} s")
                    + (" (gate)" if str(s) == scale else ""),
                ]
                + [mean(v, *c, "clusters_per_day", digits=1)]
                + [mean(v, *c, "time_coverage", show=_pct), mean(v, *c, "mean_agreement", digits=2)]
                + [mean(v, *c, k, show=_pct) for k in ("precision", "opposite_rate", "hit_rate")]
                + [mean(v, *c, "inside_precision", show=_pct)]
                + [mean(v, *c, "utility_per_cluster", digits=2)]
                + [mean(v, *c, "episodes_detected", show=_pct), *p]
            )
    head = ["", "Scale", "A day", "Time open", "Agreement", "Precision", "Opposite", "Hit rate"]
    out += _table(
        [*head, "Inside", "Utility", "Episodes found", "p precision", "p hit rate", "p found"], rows
    )

    out += ["## Success gate", ""]
    rows = [
        [f"**{v}**", "passed" if g["passed"] else "not passed"]
        + ["yes" if x else "no" for x in g["checks"].values()]
        for v, g in a["gates"].items()
    ]
    head = ["", "Gate", "Signals earn", "Enough signals", "Beats baselines", "Clusters beat null"]
    out += _table(head, rows)

    out += ["## Training", ""]
    rows = []
    for v in VARIANTS:
        curve = np.mean([r["val_log_loss_by_epoch"] for r in a["variants"][v].values()], axis=0)
        gb = lambda x: _num(x / 1e9, 1)  # noqa: E731
        rows.append(
            [f"**{v}**", " ".join(f"{x:.4f}" for x in curve)]
            + [mean(v, "cost", "total_s", show=lambda x: _num(x / 60, 1))]
            + [mean(v, "cost", "train_samples_per_s", digits=0)]
            + [mean(v, "cost", "idle_share", show=_pct)]
            + [mean(v, "cost", k, show=gb) for k in ("device_bytes_max", "footprint_bytes_max")]
            + [mean(v, "calibration", "UP", "ece"), mean(v, "calibration", "DOWN", "ece")]
        )
    head = ["", "Val log-loss by epoch", "Minutes", "Samples/s", "Idle", "GPU (GB)"]
    out += _table([*head, "Footprint (GB)", "ECE UP", "ECE DOWN"], rows)
    out += [
        "A curve still falling at the last epoch means undertrained, not worse.",
        "",
    ]
    return "\n".join(out)
