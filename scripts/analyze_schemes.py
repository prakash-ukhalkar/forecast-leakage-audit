"""Analyse the comparison of validation schemes (simulated and real data).

Inputs : results/synthetic/schemes_cells.csv, results/final/extension/tables/real_schemes_cells.csv
         and the matching *_refit_truth.csv files (scripts/refit_truth.py)
Outputs: results/final/extension/tables/schemes_{synthetic,real}_summary.csv, schemes_{synthetic,real}_summary_foldtruth.csv (sensitivity), schemes_synthetic_by_process.csv, figure fig_schemes.*

Measures per scheme (unit = process or dataset, horizon, model, averaged over seeds):
Future error is that of one model refitted on all visible rows (the primary ground truth, common to all schemes). The sensitivity tables use instead the
error of the models fitted inside each scheme. Intervals come from a bootstrap that resamples whole series (cluster bootstrap).

  signed bias   100 (MAE_future - MAE_estimate) / MAE_future, positive = the scheme is optimistic
  absolute bias mean of |signed bias|
  spread        standard deviation of the signed bias across seeds
  selection     share of (unit, seed) cases in which the scheme picks the model with the lowest future error
  regret        excess future error of the model picked by the scheme over the best model, in percent
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SYN = ROOT / "results" / "synthetic" / "schemes_cells.csv"
REAL = ROOT / "results" / "final" / "extension" / "tables" / "real_schemes_cells.csv"
OUT = ROOT / "results" / "final" / "extension"
ORDER = ["HOLD", "EXP", "SLIDE", "MCCV", "PKF", "CPCV", "RAND", "KFOLD", "KSIZE"]
RNG = np.random.default_rng(0)
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "savefig.dpi": 300})


def boot(u: pd.Series, n=2000):
    """Mean and 95% interval of unit values, resampling the series (first index level) as clusters."""
    groups = [g.to_numpy() for _, g in u.groupby(level=0)]
    m = [np.concatenate([groups[i] for i in RNG.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
    return float(u.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarise(df: pd.DataFrame, unit_cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    df["bias"] = 100 * (df.mae_true - df.mae_est) / df.mae_true
    rows = []
    case_cols = unit_cols[:-1] + ["seed"]  # a case = one series/dataset, horizon and seed; the models are compared within it
    for sch in ORDER:
        d = df[df.scheme == sch]
        # signed bias per unit (seeds averaged)
        u = d.groupby(unit_cols).bias.mean()
        m, lo, hi = boot(u)
        spread = d.groupby(unit_cols).bias.std().mean()
        # model selection
        sel, reg = [], []
        for _, g in d.groupby(case_cols):
            if len(g) < 2:
                continue
            best_true = g.loc[g.mae_true.idxmin()]
            picked = g.loc[g.mae_est.idxmin()]
            sel.append(picked.model == best_true.model)
            reg.append(100 * (picked.mae_true - best_true.mae_true) / best_true.mae_true)
        rows.append({"scheme": sch, "units": len(u), "bias": m, "bias_lo": lo, "bias_hi": hi, "abs_bias": float(np.abs(u).mean()),
                     "spread": float(spread), "selection_acc": 100 * float(np.mean(sel)), "regret": float(np.mean(reg)), "cases": len(sel)})
    return pd.DataFrame(rows)


def with_refit(cells: pd.DataFrame, path: Path, keys: list[str]) -> pd.DataFrame:
    on = keys + ["horizon", "seed", "model"]
    out = cells.merge(pd.read_csv(path)[on + ["mae_refit"]], on=on, how="left", validate="many_to_one")
    assert out.mae_refit.notna().all(), f"missing refit truth in {path.name}"
    return out.drop(columns="mae_true").rename(columns={"mae_refit": "mae_true"})


def main() -> None:
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    fold = pd.read_csv(SYN)
    summarise(fold, ["process", "horizon", "model"]).to_csv(OUT / "tables" / "schemes_synthetic_summary_foldtruth.csv", index=False)
    syn = with_refit(fold, SYN.with_name("schemes_refit_truth.csv"), ["process"])
    S = summarise(syn, ["process", "horizon", "model"])
    S.to_csv(OUT / "tables" / "schemes_synthetic_summary.csv", index=False)
    byp = syn.assign(bias=100 * (syn.mae_true - syn.mae_est) / syn.mae_true).groupby(["process", "scheme"]).bias.mean().unstack("scheme")[ORDER].round(1)
    byp.to_csv(OUT / "tables" / "schemes_synthetic_by_process.csv")
    out = [("# Validation schemes", ""), ("## Simulated series", S.round(2).to_markdown(index=False)), ("## By process", byp.to_markdown())]
    R = None
    if REAL.is_file():
        fold_r = pd.read_csv(REAL)
        F = summarise(fold_r, ["dataset_id", "horizon", "model"])
        F.to_csv(OUT / "tables" / "schemes_real_summary_foldtruth.csv", index=False)
        real = with_refit(fold_r, REAL.with_name("real_schemes_refit_truth.csv"), ["dataset_id"])
        byd = real.assign(bias=100 * (real.mae_true - real.mae_est) / real.mae_true).groupby(["dataset_id", "scheme"]).bias.mean().unstack("scheme")[ORDER].round(1)
        byd.to_csv(OUT / "tables" / "schemes_real_by_dataset.csv")
        R = summarise(real, ["dataset_id", "horizon", "model"])
        R.to_csv(OUT / "tables" / "schemes_real_summary.csv", index=False)
        out += [("## Real data", R.round(2).to_markdown(index=False)), ("## Real data by dataset", byd.to_markdown()),
                ("## Real data, fold-model truth (sensitivity)", F.round(2).to_markdown(index=False))]
    (ROOT / "results" / "final" / "SCHEMES_SUMMARY.md").write_text("\n\n".join(f"{a}\n{b}" for a, b in out), encoding="utf-8")

    fig, axs = plt.subplots(1, 2 if R is not None else 1, figsize=(7.4 if R is not None else 4.2, 3.2), sharey=False)
    axs = np.atleast_1d(axs)
    colours = {"HOLD": "#4c78a8", "EXP": "#4c78a8", "SLIDE": "#4c78a8", "MCCV": "#4c78a8", "PKF": "#f58518", "CPCV": "#f58518", "RAND": "#e45756", "KFOLD": "#e45756", "KSIZE": "#e45756"}
    for ax, tab, lab in zip(axs, [S] + ([R] if R is not None else []), ["(a) simulated", "(b) real"]):
        t = tab.set_index("scheme").loc[ORDER]
        ax.errorbar(range(len(ORDER)), t.bias, yerr=[t.bias - t.bias_lo, t.bias_hi - t.bias], fmt="none", ecolor="#444", capsize=3, lw=1)
        for i, s in enumerate(ORDER):
            ax.scatter(i, t.bias.iloc[i], color=colours[s], marker="o" if colours[s] == "#4c78a8" else ("s" if colours[s] == "#f58518" else "^"), s=34, zorder=3)
        ax.axhline(0, color="#666", lw=0.8)
        ax.set_xticks(range(len(ORDER)))
        ax.set_xticklabels(ORDER, rotation=45, ha="right")
        ax.text(0.03, 0.96, lab, transform=ax.transAxes, fontsize=9, weight="bold", va="top")
    axs[0].set_ylabel("Signed bias (%)")
    for ext in ("png", "pdf", "eps"):
        fig.savefig(OUT / "figures" / f"fig_schemes.{ext}", bbox_inches="tight")
    fig.savefig(OUT / "figures" / "fig_schemes.tiff", bbox_inches="tight", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("\n\n".join(f"{a}\n{b}" for a, b in out))


if __name__ == "__main__":
    main()
