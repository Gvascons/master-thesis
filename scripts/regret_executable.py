"""Regret normalizado das políticas executáveis de um modelo só (cap. 5).

Para cada conjunto e grade (11 ou 14 modelos), regret(M) = |m* - m_M| /
|m* - m^-|, com m* e m^- a melhor e a pior métrica principal da grade no
conjunto (AUC na binária, log-loss na multiclasse, RMSE na regressão) e
m_M a do modelo M. Políticas: sempre-TabFM (grade de 14) e sempre-TabPFN
(grades de 11 e 14), sobre os 17 conjuntos em que os modelos de fundação
operam (sem o helena).

Saída: results/aggregated/regret_executable.csv (por conjunto) e o resumo
(média, mediana, pior caso) no stdout.
Uso: uv run python scripts/regret_executable.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / "results" / "aggregated"
PRIMARY = {"binary": ("roc_auc", True), "multiclass": ("log_loss", False), "regression": ("rmse", False)}
CORE = ["xgboost", "lightgbm", "catboost", "mlp", "ft_transformer", "saint", "tabnet",
        "stab", "realmlp", "tabm", "tabpfn"]


def main() -> None:
    test = pd.read_csv(AGG / "test_results.csv")
    rows = []
    for grid, models in (("11", CORE), ("14", sorted(test.model.unique()))):
        for (ds, task), g in test[test.model.isin(models)].groupby(["dataset", "task_type"]):
            metric, higher = PRIMARY[task]
            vals = g.set_index("model")[metric].dropna()
            best = vals.max() if higher else vals.min()
            worst = vals.min() if higher else vals.max()
            for pol in ("tabfm", "tabpfn"):
                if pol not in vals.index:
                    continue
                rows.append({"grade": grid, "dataset": ds, "politica": f"sempre-{pol}",
                             "regret": abs(best - vals[pol]) / abs(best - worst)})
    out = pd.DataFrame(rows)
    out.to_csv(AGG / "regret_executable.csv", index=False)
    summ = out.groupby(["grade", "politica"]).regret.agg(["count", "mean", "median", "max"])
    print(summ.round(3).to_string())
    worst = out.loc[out.groupby(["grade", "politica"]).regret.idxmax(), ["grade", "politica", "dataset", "regret"]]
    print(worst.to_string(index=False))


if __name__ == "__main__":
    main()
