"""Leitura bayesiana de um modelo de referência contra cada outro, na
classificação binária (cap. 4).

Mesma posterior do restante do estudo (signed-rank bayesiano de Benavoli et
al., 2017; pseudo-observação em zero com peso 0,6; ROPE de 0,005, 0,01 e
0,02 de AUC; 10 conjuntos do hold-out), com as duas formas de resumo:
  - E[theta] por região (critério brando: E[theta_ROPE] > 0,5);
  - fração de amostras em que cada região é a mais provável (convenção de
    Benavoli/baycomp; critério estrito: >= 0,95).
Diferença orientada como referência - modelo (positivo favorece a referência).

Saídas (geradas juntas):
  results/aggregated/bayes_tabfm.csv          TabFM contra os 13 (grade de 14)
  results/aggregated/bayes_tabpfn_nucleo.csv  TabPFN contra os 10 (núcleo de 11)
Uso: uv run python scripts/bayes_tabfm.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.enrichments import (  # noqa: E402
    bayesian_signed_rank,
    bayesian_signed_rank_probs,
)

AGG = ROOT / "results" / "aggregated"
CORE = ["xgboost", "lightgbm", "catboost", "mlp", "ft_transformer", "saint", "tabnet",
        "tabpfn", "stab", "realmlp", "tabm"]

RUNS = (
    ("tabfm", None, "bayes_tabfm.csv"),
    ("tabpfn", CORE, "bayes_tabpfn_nucleo.csv"),
)


def bayes_table(wide: pd.DataFrame, ref: str) -> pd.DataFrame:
    rows = []
    for rope in (0.005, 0.01, 0.02):
        for b in wide.columns:
            if b == ref:
                continue
            diff = (wide[ref] - wide[b]).dropna().to_numpy()
            e_w, e_r, e_b = bayesian_signed_rank(diff, rope)
            f_w, f_r, f_b = bayesian_signed_rank_probs(diff, rope)
            rows.append({"rope": rope, "vs": b,
                         "E_pior": e_w, "E_equiv": e_r, "E_melhor": e_b,
                         "frac_pior": f_w, "frac_equiv": f_r, "frac_melhor": f_b})
    return pd.DataFrame(rows)


def main() -> None:
    test = pd.read_csv(AGG / "test_results.csv")
    wide_all = test[test.task_type == "binary"].pivot(index="dataset", columns="model",
                                                      values="roc_auc")
    for ref, models, fname in RUNS:
        wide = wide_all if models is None else wide_all[models]
        out = bayes_table(wide, ref)
        out.to_csv(AGG / fname, index=False)
        print(f"\n== {ref} ({fname}), ROPE 0,01")
        with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 140):
            print(out[out.rope == 0.01].to_string(index=False))


if __name__ == "__main__":
    main()
