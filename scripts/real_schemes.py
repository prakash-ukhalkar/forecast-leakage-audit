"""Comparison of validation schemes against held-out future data on the real datasets.

The first 80% of each (truncated) series is the visible data on which every scheme estimates the error. The model(s) fitted inside the scheme are then
applied to the final block that follows after a purge gap, which serves as the deployment data. The single future block makes the ground truth noisy for one
case, so conclusions rest on the aggregate over datasets, horizons, seeds and models.

Usage: python scripts/real_schemes.py --n-jobs 3
Output: results/final/extension/tables/real_schemes_cells.csv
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
from sdg_leakage_audit.evaluation import runner as R  # noqa: E402
from sdg_leakage_audit.utils.io import read_yaml  # noqa: E402

OUT = ROOT / "results" / "final" / "extension" / "tables"
DATASETS = ["household_power_consumption", "appliances_energy_prediction", "air_quality_uci", "beijing_multisite_air_quality", "jena_climate",
            "ett_h1", "beijing_multisite_air_quality@Huairou", "beijing_multisite_air_quality@Dongsi"]
MAX_ROWS = 12000


def prepare(dataset_id: str, h: int):
    cfg = read_yaml(ROOT / "configs" / "datasets.yaml")["datasets"][dataset_id.partition("@")[0]]
    target, season = cfg["target_column"], cfg["season_length"]
    df = R._load_dataset_frame(dataset_id)
    X, y, _ = R._build_direct_horizon_xy(df, target, h)
    sf = R._seasonal_forecast_for_index(df, target, season, h, X.index)
    ok = ~np.isnan(sf)
    X, y = X.loc[ok], y.loc[ok]
    X, y = X.iloc[-MAX_ROWS:], y.iloc[-MAX_ROWS:]
    n_vis = int(0.8 * len(X))
    return X.iloc[:n_vis], y.iloc[:n_vis], X.iloc[n_vis + h :], y.iloc[n_vis + h :], target


def run_job(dataset_id: str, h: int, seed: int) -> list[dict]:
    models_cfg = read_yaml(ROOT / "configs" / "models.yaml")["models"]
    Xp, yp, Xf, yf, target = prepare(dataset_id, h)
    # the shared helpers name the target "y" only for the recurrent branch, which is not used here
    rows = W.evaluate_schemes(Xp, yp, Xf, yf, h, seed, models_cfg)
    for r in rows:
        r.update({"dataset_id": dataset_id, "horizon": h, "seed": seed, "n_visible": len(Xp), "n_future": len(Xf)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=3)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ck = ROOT / "results" / "metrics" / "real_schemes_checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    cfgs = read_yaml(ROOT / "configs" / "datasets.yaml")["datasets"]
    jobs = [(d, h, s) for d in DATASETS for h in cfgs[d.partition("@")[0]]["forecast_horizons"] for s in a.seeds]

    def do(d, h, s):
        f = ck / f"{d.replace('@', '_')}__h{h}__s{s}.csv"
        if f.is_file():
            return pd.read_csv(f)
        df = pd.DataFrame(run_job(d, h, s))
        df.to_csv(f, index=False)
        return df

    print(f"{len(jobs)} jobs", flush=True)
    parts = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(do)(*j) for j in jobs)
    pd.concat(parts, ignore_index=True).to_csv(OUT / "real_schemes_cells.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
