#!/usr/bin/env python3
"""Nota de identidade do california_housing (alvo binarizado na mediana).

Sobre o alvo {0, 1}, o MSE de um regressor tem a forma do escore de Brier, e o
RMSE é a raiz dele. Como o regressor não é obrigado a prever dentro de [0, 1],
este script mede, no hold-out da análise por instância (4.127 linhas, não as 5
dobras externas), a fração de predições fora de [0, 1] e o RMSE com e sem
corte em [0, 1]. Brier = RMSE ao quadrado.

Entrada: results/complementarity/preds_<modelo>_california_housing.parquet
         (gerados por scripts/complementarity_analysis.py).
Saída:   results/complementarity/california_brier_check.csv

Uso: uv run python scripts/california_brier_check.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parents[1] / "results" / "complementarity"
rows = []
for model in ["xgboost", "tabpfn", "tabfm"]:
    d = pd.read_parquet(DIR / f"preds_{model}_california_housing.parquet")
    y, p = d["y_true"].to_numpy(), d["y_pred"].to_numpy()
    pc = np.clip(p, 0.0, 1.0)
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    rmse_clip = float(np.sqrt(np.mean((pc - y) ** 2)))
    rows.append({
        "model": model, "n": len(d),
        "frac_outside_01": float(np.mean((p < 0) | (p > 1))),
        "pred_min": float(p.min()), "pred_max": float(p.max()),
        "rmse": rmse, "rmse_clip": rmse_clip,
        "brier": rmse ** 2, "brier_clip": rmse_clip ** 2,
    })
out = pd.DataFrame(rows)
out.to_csv(DIR / "california_brier_check.csv", index=False, float_format="%.6f")
print(out.to_string(index=False))
