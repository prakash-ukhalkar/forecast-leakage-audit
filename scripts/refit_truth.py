"""Common ground truth for the scheme comparison: each model is refitted once on all visible rows and scored on the future block.

The scheme estimates are not recomputed. Every scheme is then compared with the same deployment error for a given series, horizon, seed and model.

Usage: python scripts/refit_truth.py --n-jobs 3
Output: results/synthetic/schemes_refit_truth.csv, results/final/extension/tables/real_schemes_refit_truth.csv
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

import synthetic_schemes as W  # noqa: E402
import real_schemes as Q  # noqa: E402
from sdg_leakage_audit.utils.io import read_yaml  # noqa: E402


def refit(Xp, yp, Xf, yf, h, seed, models_cfg) -> list[dict]:
    rows = []
    for model in W.S.MODELS:
        (pred,) = W.S.model_fit_predict(model, seed, models_cfg, Xp, yp, [Xf])
        rows.append({"model": model, "mae_refit": float(np.mean(np.abs(yf.to_numpy() - pred)))})
    return rows


def synthetic_job(process: str, h: int, seed: int) -> list[dict]:
    # reuse the data construction of synthetic_schemes.run_job and replace only the evaluation step
    original = W.evaluate_schemes
    W.evaluate_schemes = refit
    try:
        return W.run_job(process, h, seed)
    finally:
        W.evaluate_schemes = original


def real_job(dataset_id: str, h: int, seed: int) -> list[dict]:
    models_cfg = read_yaml(ROOT / "configs" / "models.yaml")["models"]
    Xp, yp, Xf, yf, _ = Q.prepare(dataset_id, h)
    rows = refit(Xp, yp, Xf, yf, h, seed, models_cfg)
    for r in rows:
        r.update({"dataset_id": dataset_id, "horizon": h, "seed": seed})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=3)
    a = ap.parse_args()
    for fn, cells, out, keys in [
        (synthetic_job, ROOT / "results/synthetic/schemes_cells.csv", ROOT / "results/synthetic/schemes_refit_truth.csv", ["process", "horizon", "seed"]),
        (real_job, ROOT / "results/final/extension/tables/real_schemes_cells.csv",
         ROOT / "results/final/extension/tables/real_schemes_refit_truth.csv", ["dataset_id", "horizon", "seed"]),
    ]:
        jobs = pd.read_csv(cells)[keys].drop_duplicates().itertuples(index=False, name=None)
        parts = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(fn)(j[0], int(j[1]), int(j[2])) for j in jobs)
        pd.DataFrame([r for p in parts for r in p]).to_csv(out, index=False)
        print("written", out, flush=True)


if __name__ == "__main__":
    main()
