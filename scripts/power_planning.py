"""Limites de poder do desenho e estimativa de planejamento (cap. 3, Seção 3.7).

Gera results/aggregated/power_planning.csv com:
  1. o menor valor-p bilateral exato do Wilcoxon pareado por N (2 / 2^N) e o
     menor p ajustado por Holm para m comparações (m * 2 / 2^N, limitado a 1);
  2. a diferença crítica de Nemenyi, CD = q_alpha * sqrt(k(k+1) / 6N), para
     k = 11 e k = 14, e o menor N com CD abaixo da distância observada entre
     as colocações médias do TabFM e do XGBoost na classificação binária;
  3. a meia-largura do IC95 por bootstrap percentil (por linhas, B = 10.000,
     o mesmo B do protocolo) da AUC do XGBoost no hold-out do adult e do
     credit_g, a precisão de uma única partição.

Colunas da saída: item, caso, N (conjuntos ou linhas), m (comparações),
valor (o número principal do item) e uma coluna própria por grandeza
auxiliar (p_ajustado_holm, q_nemenyi, cd_com_n_menos_1), vazia quando
não se aplica.

O item 2 é estimativa de planejamento: supõe que as colocações médias se
mantêm com mais conjuntos e é um limite inferior ("pelo menos"), porque o
TabFM foi destacado por ter liderado, o que tende a inflar o efeito.

Uso: uv run python scripts/power_planning.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import studentized_range
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / "results" / "aggregated"
COMP = ROOT / "results" / "complementarity"
ALPHA = 0.05


def wilcoxon_floor(n: int) -> float:
    return 2.0 / 2**n


def nemenyi_q(k: int, alpha: float = ALPHA) -> float:
    return float(studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2))


def critical_difference(k: int, n: int) -> float:
    return nemenyi_q(k) * np.sqrt(k * (k + 1) / (6.0 * n))


def bootstrap_halfwidth(y: np.ndarray, s: np.ndarray, b: int = 10_000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(b):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float((hi - lo) / 2)


def main() -> None:
    rows = []

    # 1. pisos do Wilcoxon e de Holm
    for task, n, m in [
        ("binaria_todos_pares_k14", 10, 91),
        ("binaria_todos_pares_k11", 10, 55),
        ("binaria_contra_controle_k14", 10, 13),
        ("multiclasse", 3, 1),
        ("regressao_benchmark", 5, 1),
    ]:
        floor = wilcoxon_floor(n)
        rows.append({"item": "piso_wilcoxon", "caso": task, "N": n, "m": m,
                     "valor": floor, "p_ajustado_holm": min(1.0, m * floor)})

    # 2. diferença crítica e N necessário
    test = pd.read_csv(AGG / "test_results.csv")
    binary = test[test.task_type == "binary"].pivot(index="dataset", columns="model", values="roc_auc")
    ranks = binary.rank(axis=1, ascending=False).mean()
    gap = float(ranks["xgboost"] - ranks["tabfm"])
    for k in (11, 14):
        rows.append({"item": "cd_nemenyi", "caso": f"k{k}", "N": 10,
                     "valor": critical_difference(k, 10), "q_nemenyi": nemenyi_q(k)})
    n_needed = next(n for n in range(10, 1000) if critical_difference(14, n) < gap)
    rows.append({"item": "n_minimo_cd_tabfm_xgboost", "caso": f"distancia={gap:.2f}", "N": n_needed,
                 "valor": critical_difference(14, n_needed),
                 "cd_com_n_menos_1": critical_difference(14, n_needed - 1)})

    # 3. precisão de uma partição de teste
    for ds in ("adult", "credit_g"):
        p = pd.read_parquet(COMP / f"preds_xgboost_{ds}.parquet")
        hw = bootstrap_halfwidth(p["y_true"].to_numpy(), p["p1"].to_numpy())
        rows.append({"item": "meia_largura_ic95_auc_xgboost", "caso": ds, "N": len(p), "valor": hw})

    out = pd.DataFrame(rows, columns=["item", "caso", "N", "m", "valor", "p_ajustado_holm",
                                       "q_nemenyi", "cd_com_n_menos_1"])
    out.to_csv(AGG / "power_planning.csv", index=False)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 140):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
