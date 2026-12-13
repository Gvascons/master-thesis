"""Testes globais da classificação binária no hold-out (cap. 4).

Para as duas grades (núcleo de 11 e grade de 14), nos 10 conjuntos binários:
  - Friedman (qui-quadrado) e a correção F de Iman-Davenport, com os p;
  - decomposição da variância dos postos (postos de 1 a k por conjunto, sem
    normalizar por k): parcela do modelo, da família, do modelo dentro da
    família e resíduo (interação modelo x conjunto mais ruído, inseparáveis
    com uma observação por célula). A parcela da família é a de
    src.evaluation.enrichments.family_variance_decomposition.

Saída: results/aggregated/global_tests.csv
Uso: uv run python scripts/global_tests.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from scipy.stats import f as f_dist
from scipy.stats import friedmanchisquare

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.enrichments import family_variance_decomposition  # noqa: E402

AGG = ROOT / "results" / "aggregated"
CORE = ["xgboost", "lightgbm", "catboost", "mlp", "ft_transformer", "saint", "tabnet",
        "stab", "realmlp", "tabm", "tabpfn"]
FAMILY = {"xgboost": "gbdt", "lightgbm": "gbdt", "catboost": "gbdt",
          "tabpfn": "fm", "tabfm": "fm"}


def main() -> None:
    test = pd.read_csv(AGG / "test_results.csv")
    wide = test[test.task_type == "binary"].pivot(index="dataset", columns="model",
                                                  values="roc_auc")
    rows = []
    for grade, models in (("11", CORE), ("14", sorted(wide.columns))):
        w = wide[models].dropna()
        n, k = w.shape
        chi2, p_chi2 = friedmanchisquare(*[w[m].to_numpy() for m in models])
        f_id = (n - 1) * chi2 / (n * (k - 1) - chi2)
        p_f = f_dist.sf(f_id, k - 1, (k - 1) * (n - 1))

        ranks = w.rank(axis=1, ascending=False)
        fam = {m: FAMILY.get(m, "dl") for m in models}
        vd = family_variance_decomposition(ranks, fam)
        grand = ranks.to_numpy().mean()
        ss_model = n * ((ranks.mean(axis=0) - grand) ** 2).sum()
        eta_model = ss_model / vd["ss_total"]
        rows.append({
            "grade": grade, "n_conjuntos": n, "k_modelos": k,
            "friedman_chi2": chi2, "friedman_p": p_chi2,
            "iman_davenport_F": f_id, "iman_davenport_p": p_f,
            "eta2_modelo": eta_model, "eta2_familia": vd["eta_squared"],
            "eta2_dentro_familia": eta_model - vd["eta_squared"],
            "eta2_residuo": 1 - eta_model,
            "familia_sobre_modelo": vd["eta_squared"] / eta_model,
        })
    out = pd.DataFrame(rows)
    out.to_csv(AGG / "global_tests.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(out.T.to_string())


if __name__ == "__main__":
    main()
