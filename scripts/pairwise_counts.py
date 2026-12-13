"""Contagens par a par no hold-out e tamanho de efeito pareado (cap. 4).

Para cada par (A, B) e tarefa, conta em quantos conjuntos A tem métrica
principal melhor que B (AUC maior na binária; RMSE menor na regressão),
a diferença média e mediana (A - B na AUC; B - A no RMSE, de modo que
positivo favorece A), o d_z pareado (média / desvio-padrão das diferenças)
e o IC95 do d_z por bootstrap percentil sobre os conjuntos
(20.000 reamostragens, semente 0).

Pares: TabFM e TabPFN contra cada um dos demais modelos. Para cada par,
o p bilateral exato do Wilcoxon pareado e o p ajustado por Holm no desenho
"um modelo contra os demais" (13 comparações), que não foi pré-especificado
para o TabFM: as duas leituras são relatadas no cap. 4.
Saída: results/aggregated/pairwise_counts.csv

As contagens são descritivas (classe B do PLANO-ENQUADRAMENTO): nenhum
par foi especificado antes como confirmatório, e o p sem correção não é
lido como significância.

Uso: uv run python scripts/pairwise_counts.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / "results" / "aggregated"
METRIC = {"binary": ("roc_auc", +1), "regression": ("rmse", -1)}
B, SEED = 20_000, 0


def dz(x: np.ndarray) -> float:
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else np.nan


def dz_ci(x: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    samples = x[idx]
    sd = samples.std(axis=1, ddof=1)
    vals = np.where(sd > 0, samples.mean(axis=1) / np.where(sd > 0, sd, 1), np.nan)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    test = pd.read_csv(AGG / "test_results.csv")
    rows = []
    for task, (metric, sign) in METRIC.items():
        wide = test[test.task_type == task].pivot(index="dataset", columns="model", values=metric)
        for a in ("tabfm", "tabpfn"):
            for b in wide.columns:
                if b == a:
                    continue
                pair = wide[[a, b]].dropna()
                diff = sign * (pair[a] - pair[b]).to_numpy()
                lo, hi = dz_ci(diff)
                rows.append({
                    "tarefa": task, "A": a, "B": b, "N": len(diff),
                    "vitorias_A": int((diff > 0).sum()), "empates": int((diff == 0).sum()),
                    "dif_media": diff.mean(), "dif_mediana": float(np.median(diff)),
                    "d_z": dz(diff), "d_z_ic95_inf": lo, "d_z_ic95_sup": hi,
                    "wilcoxon_p": float(wilcoxon(diff, alternative="two-sided", method="exact").pvalue),
                })
    out = pd.DataFrame(rows)
    # Holm no desenho "um contra os demais" (Demsar 2006, 3.2.2), por tarefa e controle.
    out["holm_contra_controle"] = np.nan
    for (_, _), g in out.groupby(["tarefa", "A"]):
        order = g["wilcoxon_p"].sort_values().index
        m = len(order)
        running = 0.0
        for i, ix in enumerate(order):
            running = max(running, min(1.0, (m - i) * out.at[ix, "wilcoxon_p"]))
            out.at[ix, "holm_contra_controle"] = running
    out.to_csv(AGG / "pairwise_counts.csv", index=False)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
