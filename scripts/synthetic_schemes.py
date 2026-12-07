"""Comparison of validation schemes against ground truth on simulated series.

Schemes (fold generators over the visible rows, purge gap = horizon unless stated):
  HOLD   chronological hold-out, 70/20 with purge gap (the corrected baseline P0)
  EXP    expanding-window blocked CV, 5 folds (P6B, also known as rolling-origin or prequential evaluation)
  SLIDE  sliding-window blocked CV, 5 folds with fixed-size training windows
  MCCV   Monte Carlo CV with 5 random forecast origins (causal)
  PKF    purged K-fold with embargo, 5 folds (uses rows after the test fold)
  CPCV   combinatorial purged CV, 5 groups with 2 test groups (10 splits)
  RAND   random split 70/20 (P1)
  KFOLD  shuffled 5-fold CV (P6)
  KSIZE  size-matched shuffled CV (P6S)

For every scheme, model and simulated series the estimate is compared with the error on fresh future data (ground truth). The output
supports three measures: signed bias, absolute bias, and model-selection accuracy (does the scheme pick the model with the lowest true error?).

Usage: python scripts/synthetic_schemes.py --n-jobs 5
Output: results/synthetic/schemes_cells.csv
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

import synthetic_groundtruth as S  # noqa: E402
from sdg_leakage_audit.evaluation import runner as R  # noqa: E402
from sdg_leakage_audit.features.build import build_feature_matrix  # noqa: E402
from sdg_leakage_audit.protocols.splitters import (  # noqa: E402
    blocked_cv_splits,
    chronological_split_with_gap,
    combinatorial_purged_splits,
    monte_carlo_forward_splits,
    purged_kfold_splits,
    random_split,
    shuffled_kfold_splits,
    size_matched_shuffled_splits,
)
from sdg_leakage_audit.utils.io import read_yaml  # noqa: E402

OUT = ROOT / "results" / "synthetic"
SCHEMES = ["HOLD", "EXP", "SLIDE", "MCCV", "PKF", "CPCV", "RAND", "KFOLD", "KSIZE"]


def make_folds(scheme: str, n: int, h: int, seed: int):
    if scheme == "HOLD":
        return [chronological_split_with_gap(n, 0.7, 0.2, h)]
    if scheme == "EXP":
        return blocked_cv_splits(n, 5, horizon=h, expanding=True)
    if scheme == "SLIDE":
        return blocked_cv_splits(n, 5, horizon=h, expanding=False)
    if scheme == "MCCV":
        return monte_carlo_forward_splits(n, 5, h, seed=seed)
    if scheme == "PKF":
        return purged_kfold_splits(n, 5, h)
    if scheme == "CPCV":
        return combinatorial_purged_splits(n, 5, 2, h)
    if scheme == "RAND":
        return [random_split(n, 0.7, 0.2, seed=seed)]
    if scheme == "KFOLD":
        return shuffled_kfold_splits(n, 5, seed=seed)
    if scheme == "KSIZE":
        return size_matched_shuffled_splits(n, 5, horizon=h, seed=seed)
    raise ValueError(scheme)


def evaluate_schemes(Xp: pd.DataFrame, yp: pd.Series, Xf: pd.DataFrame, yf: pd.Series, h: int, seed: int, models_cfg: dict, models=S.MODELS) -> list[dict]:
    n = len(Xp)
    rows = []
    for model in models:
        for sch in SCHEMES:
            est, tru = [], []
            for tr, te in make_folds(sch, n, h, seed):
                Xtr, ytr, Xte, yte = Xp.iloc[tr], yp.iloc[tr], Xp.iloc[te], yp.iloc[te]
                p_est, p_fut = S.model_fit_predict(model, seed, models_cfg, Xtr, ytr, [Xte, Xf])
                est.append(float(np.mean(np.abs(yte.to_numpy() - p_est))))
                tru.append(float(np.mean(np.abs(yf.to_numpy() - p_fut))))
            rows.append({"model": model, "scheme": sch, "mae_est": float(np.mean(est)), "mae_true": float(np.mean(tru)), "n_splits": len(est)})
    return rows


def run_job(process: str, h: int, seed: int) -> list[dict]:
    kind, par = S.PROCESSES[process]
    models_cfg = read_yaml(ROOT / "configs" / "models.yaml")["models"]
    rng = np.random.default_rng(1000 * seed + 17)
    y = S.simulate(kind, par, S.N + S.N_FUT + h, rng)
    idx = pd.date_range("2020-01-01", periods=len(y), freq="h")
    df = pd.DataFrame({"y": y}, index=idx)
    feats = build_feature_matrix(df, "y", lags=S.LAGS, rolling_windows=S.LAGS, include_calendar=True)
    full = pd.concat([df, feats.drop(columns=[c for c in feats.columns if c in df.columns])], axis=1)
    full = full.drop(columns=[c for c in full.columns if c.startswith(("month", "day_of_year"))])
    Xp, yp, _ = R._build_direct_horizon_xy(full.iloc[: S.N], "y", h)
    Xall, yall, _ = R._build_direct_horizon_xy(full, "y", h)
    fut = Xall.index >= idx[S.N + h]
    rows = evaluate_schemes(Xp, yp, Xall[fut], yall[fut], h, seed, models_cfg)
    for r in rows:
        r.update({"process": process, "horizon": h, "seed": seed})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--seeds", nargs="*", type=int, default=list(range(6)))
    ap.add_argument("--processes", nargs="*", default=["ar1_0.6", "ar1_0.9", "ar1_0.98", "seas_ar1_0.9", "ar2_osc", "tar_0.9_0.3"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / "schemes_checkpoints"
    ck.mkdir(exist_ok=True)
    jobs = [(p, h, s) for p in a.processes for h in S.HORIZONS for s in a.seeds]

    def do(p, h, s):
        f = ck / f"{p}__h{h}__s{s}.csv"
        if f.is_file():
            return pd.read_csv(f)
        d = pd.DataFrame(run_job(p, h, s))
        d.to_csv(f, index=False)
        return d

    print(f"{len(jobs)} jobs", flush=True)
    parts = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(do)(*j) for j in jobs)
    pd.concat(parts, ignore_index=True).to_csv(OUT / "schemes_cells.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
